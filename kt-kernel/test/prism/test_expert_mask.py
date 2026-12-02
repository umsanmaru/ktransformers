#!/usr/bin/env python
# coding=utf-8
"""Prism partial — per-expert skip mask (`set_node_gpu_experts_mask`) for every partial kernel.

Contract (moe_base.hpp, "per-expert skip mask"): with expert e masked on a node, that node
contributes exactly zero for every routed slot that selects e, in both phases (gate/up and down),
and does no per-row work for e. The node's column range of a masked slot is written with zeros
(never left stale), because the caller adds the partials. Unmasked slots are bit-identical to an
unmasked call. The mask array is read through its pointer at the start of each call, so writing it
in place between calls (the cold-hybrid path) and re-setting the pointer (the expert-pool path)
both take effect on the next call.

Covered: every key in `_PARTIAL_MOE_CLASSES` that loads at this geometry, M = 1 (decode, dense and
sparse) and M > 1, one and two NUMA nodes, direct and task (CPUInfer.submit) entry points.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
import torch
from kt_kernel import kt_kernel_ext
from kt_kernel.experts_partial import PartialMoEWrapper, _PARTIAL_MOE_CLASSES

E, TOPK, H, I = 8, 4, 512, 512
GU_OFF, GU_ROWS = 128, 384  # 128-aligned (fp8 b128 blocks)
DN_OFF, DN_ROWS = 0, 256
MAX_LEN = 48
THREADS = 4
NG, GRID, PMAX, RENORM_IT = 201, 0.005, 0.9, 3

KERNELS = [
    "kt_amx_bf16",
    "kt_tile_k2_bf16",
    "kt_tile_k2_bf16_nopf",
    "kt_tile_k1_bf16",
    "kt_amx_fp4",
    "kt_tile_k2_mxfp4",
    "kt_tile_k2_fp8b128",
    "kt_tile_k1_fp8b128",
    "kt_tile_k2_fp8pt",
    "kt_tile_k1_fp8pt",
]
QLENS = [1, 3, 40]


def _cpuinfer(nodes):
    cfg = kt_kernel_ext.WorkerPoolConfig()
    cfg.subpool_count = nodes
    cfg.subpool_numa_map = [0] * nodes
    cfg.subpool_thread_count = [THREADS] * nodes
    return kt_kernel_ext.CPUInfer(cfg)


_POOLS = {}


def pool(nodes):
    if nodes not in _POOLS:
        _POOLS[nodes] = _cpuinfer(nodes)
    return _POOLS[nodes]


def _config(cpuinfer, nodes, sparse):
    cfg = kt_kernel_ext.moe.MOEConfig(E, TOPK, H, I, 0)
    cfg.max_len = MAX_LEN
    cfg.partial.enabled = True
    cfg.partial.gate.offset, cfg.partial.gate.rows = GU_OFF, GU_ROWS
    cfg.partial.up.offset, cfg.partial.up.rows = GU_OFF, GU_ROWS
    cfg.partial.down.offset, cfg.partial.down.rows = DN_OFF, DN_ROWS
    cfg.partial.n_total = I
    cfg.partial.node_gateup_n_offset = [i * (I // nodes) for i in range(nodes)]
    cfg.partial.node_gateup_n_rows = [I // nodes] * nodes
    cfg.partial.node_down_n_offset = [i * (H // nodes) for i in range(nodes)]
    cfg.partial.node_down_n_rows = [H // nodes] * nodes
    cfg.pool = cpuinfer.backend_
    if sparse:
        sp = cfg.partial.sparsity
        sp.pmax, sp.grid, sp.ng, sp.renorm_it = PMAX, GRID, NG, RENORM_IT
        sp.p_gate = sp.p_up = sp.p_down = 0.5
        sp.lam_gate = sp.lam_up = sp.lam_down = 0.0
    return cfg


def _weights(key, g):
    """Weights and scales in the format the wrapper expects for `key` (values need not be exact)."""
    shapes = {"gate": (E, I, GU_ROWS), "up": (E, I, GU_ROWS), "down": (E, H, DN_ROWS)}
    w, s = {}, {}
    for name, (e, n, k) in shapes.items():
        if "bf16" in key:
            w[name] = (torch.randn(e, n, k, generator=g) * 0.05).to(torch.bfloat16).contiguous()
        elif "fp4" in key:
            w[name] = torch.randint(0, 256, (e, n, k // 2), generator=g).to(torch.uint8).contiguous()
            s[name] = torch.ldexp(torch.ones(e, n, k // 32),
                                  torch.randint(-6, -2, (e, n, k // 32), generator=g).float()
                                  ).to(torch.bfloat16).reshape(-1).contiguous()
        else:  # fp8 e4m3, exponents 1..14 (no NaN / denormal)
            sg = torch.randint(0, 2, (e, n, k), generator=g)
            ex = torch.randint(1, 15, (e, n, k), generator=g)
            ma = torch.randint(0, 8, (e, n, k), generator=g)
            w[name] = ((sg << 7) | (ex << 3) | ma).to(torch.uint8).contiguous()
            shape = (e,) if key.endswith("fp8pt") else (e, n // 128, k // 128)
            s[name] = torch.ldexp(torch.ones(shape), torch.randint(-12, -8, shape, generator=g).float()
                                  ).reshape(-1).contiguous()
    return w, s


def _zero_thr_tables():
    """thr == 0 tables: the sparse path keeps every pair / k, so it must match the dense numbers."""
    z = lambda *shape: torch.zeros(*shape, dtype=torch.float32)
    return {
        "gate_wn_sq": z(E * GU_ROWS) + 1, "gate_pair_dot": z(E * GU_ROWS // 2),
        "up_wn_sq": z(E * GU_ROWS) + 1, "up_pair_dot": z(E * GU_ROWS // 2),
        "down_wn_sq": z(E * DN_ROWS) + 1, "down_pair_dot": z(E * DN_ROWS // 2),
        "thr_gate": z(E * NG), "thr_up": z(E * NG), "thr_down": z(E * NG),
    }


def load(key, nodes=1, sparse=False, seed=0):
    cpuinfer = pool(nodes)
    g = torch.Generator().manual_seed(seed)
    w, s = _weights(key, g)
    wrap = PartialMoEWrapper(_config(cpuinfer, nodes, sparse), cpuinfer, kernel_key=key)
    tables = None
    if sparse:
        t = _zero_thr_tables()
        tables = {n: t[n] for n, _, _ in wrap.sparsity_keys()}
    kw = {}
    if s:
        kw = dict(gate_scale=s["gate"], up_scale=s["up"], down_scale=s["down"])
    try:
        wrap.load_weights_from_tensors(w["gate"], w["up"], w["down"], sparsity_tables=tables, **kw)
    except (RuntimeError, ValueError) as exc:  # geometry or format this kernel does not take
        pytest.skip(f"{key} does not load at this geometry: {exc}")
    return wrap


def inputs(qlen, seed=7):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(qlen)]).contiguous()
    x = (torch.randn(qlen, H, generator=g) * 0.5).to(torch.bfloat16).contiguous()
    act = (torch.randn(qlen, TOPK, I, generator=g) * 0.5).to(torch.bfloat16).contiguous()
    rw = torch.full((qlen, TOPK), 1.0 / TOPK, dtype=torch.float32).contiguous()
    return ids, x, act, rw


def gateup(wrap, ids, x, rw=None, task=False):
    out = torch.full((x.shape[0], TOPK, 2 * I), float("nan"), dtype=torch.bfloat16).contiguous()
    if task:
        qlen = torch.tensor([x.shape[0]], dtype=torch.int32)
        wrap.submit_forward_gateup(qlen.data_ptr(), TOPK, ids.data_ptr(), x.data_ptr(), out.data_ptr(),
                                   weights_ptr=0 if rw is None else rw.data_ptr())
        wrap.sync()
    else:
        wrap.forward_gateup(ids, x, out, rw)
    return out


def down(wrap, ids, act, rw=None, task=False):
    out = torch.full((act.shape[0], TOPK, H), float("nan"), dtype=torch.bfloat16).contiguous()
    if task:
        qlen = torch.tensor([act.shape[0]], dtype=torch.int32)
        wrap.submit_forward_down(qlen.data_ptr(), TOPK, ids.data_ptr(), act.data_ptr(), out.data_ptr(),
                                 weights_ptr=0 if rw is None else rw.data_ptr())
        wrap.sync()
    else:
        wrap.forward_down(ids, act, out, rw)
    return out


def set_mask(wrap, nodes, mask):
    for n in range(nodes):
        wrap.set_node_gpu_experts_mask(n, mask)


def check(out, ref, ids, mask):
    """Masked slots: exactly zero. Others: bit-identical to the unmasked reference."""
    assert not torch.isnan(ref).any(), "reference left rows unwritten"
    assert ref.abs().sum() > 0, "reference is all zero; the test would prove nothing"
    sel = mask.bool()[ids]  # [qlen, k]
    assert not torch.isnan(out).any(), "masked call left rows unwritten (stale/undefined)"
    assert torch.equal(out[sel], torch.zeros_like(out[sel])), "masked expert contributed"
    assert torch.equal(out[~sel], ref[~sel]), "unmasked expert changed"


def masks():
    yield "none", torch.zeros(E, dtype=torch.uint8)
    yield "all", torch.ones(E, dtype=torch.uint8)
    m = torch.zeros(E, dtype=torch.uint8)
    m[::2] = 1
    yield "mixed", m


# ── per kernel × qlen × nodes, runtime mask API ──────────────────────
@pytest.mark.cpu
@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("qlen", QLENS)
@pytest.mark.parametrize("key", KERNELS)
def test_runtime_mask(key, qlen, nodes):
    if key not in _PARTIAL_MOE_CLASSES:
        pytest.skip(f"{key} not built")
    wrap = load(key, nodes)
    ids, x, act, _ = inputs(qlen)
    ref_gu, ref_dn = gateup(wrap, ids, x), down(wrap, ids, act)
    for name, m in masks():
        set_mask(wrap, nodes, m)  # m stays alive through the calls below
        check(gateup(wrap, ids, x), ref_gu, ids, m)
        check(down(wrap, ids, act), ref_dn, ids, m)
        check(gateup(wrap, ids, x, task=True), ref_gu, ids, m)
        check(down(wrap, ids, act, task=True), ref_dn, ids, m)
    set_mask(wrap, nodes, None)
    assert torch.equal(gateup(wrap, ids, x), ref_gu)
    assert torch.equal(down(wrap, ids, act), ref_dn)


# ── load-time mask written in place between calls (cold hybrid) ──────
@pytest.mark.cpu
@pytest.mark.parametrize("qlen", [1, 40])
@pytest.mark.parametrize("key", KERNELS)
def test_inplace_mask_toggles_next_call(key, qlen):
    nodes = 2
    wrap = load(key, nodes)
    mask = torch.zeros(E, dtype=torch.uint8)
    set_mask(wrap, nodes, mask)  # set once, right after load, then only written in place
    ids, x, act, _ = inputs(qlen, seed=3)
    ref_gu, ref_dn = gateup(wrap, ids, x), down(wrap, ids, act)
    # flip every expert routed in slot 0 of token 0, then all, then back to none
    for pattern in ([int(ids[0, 0])], list(range(E)), [], [int(ids[0, 1]), int(ids[-1, -1])]):
        mask.zero_()
        mask[pattern] = 1
        check(gateup(wrap, ids, x, task=True), ref_gu, ids, mask.clone())
        check(down(wrap, ids, act, task=True), ref_dn, ids, mask.clone())


# ── reused staging buffer, every routed expert masked (the GPU probe's case) ──
@pytest.mark.cpu
@pytest.mark.parametrize("qlen", [1, 40])
@pytest.mark.parametrize("key", KERNELS)
def test_all_masked_overwrites_reused_buffer(key, qlen):
    """Unmasked call, then the same buffer again with every routed expert masked: the second call must
    leave zeros, not the first call's partials (it used to return before writing anything)."""
    nodes = 2
    wrap = load(key, nodes)
    ids, x, act, _ = inputs(qlen, seed=9)
    mask = torch.zeros(E, dtype=torch.uint8)
    set_mask(wrap, nodes, mask)
    gu = torch.full((qlen, TOPK, 2 * I), float("nan"), dtype=torch.bfloat16)
    dn = torch.full((qlen, TOPK, H), float("nan"), dtype=torch.bfloat16)
    wrap.forward_gateup(ids, x, gu)
    wrap.forward_down(ids, act, dn)
    assert gu.abs().sum() > 0 and dn.abs().sum() > 0
    mask[ids.unique()] = 1  # every routed expert, not every expert
    wrap.forward_gateup(ids, x, gu)
    wrap.forward_down(ids, act, dn)
    assert torch.equal(gu, torch.zeros_like(gu))
    assert torch.equal(dn, torch.zeros_like(dn))


@pytest.mark.cpu
def test_mask_validation():
    wrap = load("kt_amx_bf16", 1)
    with pytest.raises(ValueError):
        wrap.set_node_gpu_experts_mask(0, torch.zeros(E, dtype=torch.bool))
    with pytest.raises(ValueError):
        wrap.set_node_gpu_experts_mask(0, torch.zeros(E + 1, dtype=torch.uint8))


# ── sparse decode (M = 1, router weights given, thr == 0) ────────────
@pytest.mark.cpu
@pytest.mark.parametrize("key", KERNELS)
def test_sparse_decode_mask(key):
    if key == "kt_amx_fp4":
        pytest.skip("dense-only kernel")
    nodes = 2
    wrap = load(key, nodes, sparse=True)
    ids, x, act, rw = inputs(1, seed=5)
    ref_gu, ref_dn = gateup(wrap, ids, x, rw), down(wrap, ids, act, rw)
    for _, m in masks():
        set_mask(wrap, nodes, m)  # m stays alive through the calls below
        check(gateup(wrap, ids, x, rw, task=True), ref_gu, ids, m)
        check(down(wrap, ids, act, rw, task=True), ref_dn, ids, m)
