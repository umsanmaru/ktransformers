#!/usr/bin/env python
# coding=utf-8
"""Prism flag-sync coordinator (cpu_backend/flag_sync.h), CPU only: no CUDA context is created.

The coordinator is driven from the host (device_flags=False, ring_host/wait_host): the same protocol the
GPU drives with stream memops, minus the memops. Checks:
- a site's tasks run inline on the coordinator and give bit-identical partials to the direct call;
- multi-task sites, the same site rung back to back, alternation of sites (no lost / stale doorbell);
- a failing task still answers the doorbell, is counted and reported;
- the idle back-off still answers (late, but answers);
- queue tasks (eager path) and flag sites interleave safely;
- signal/wait refuse host-only flags without touching CUDA.
"""

import os
import time

import pytest
import torch
from kt_kernel import kt_kernel_ext

import test_partial_moe as tp

THREADS = int(os.environ.get("KT_TEST_THREADS", "4"))

pytestmark = pytest.mark.skipif(not hasattr(kt_kernel_ext.CPUInfer, "flag_sync_start"),
                                reason="kt_kernel without flag-sync")


@pytest.fixture
def cpuinfer():
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 20000, 50, False)
    yield ci
    ci.flag_sync_stop()


def _moe(ci, seed=0):
    torch.manual_seed(seed)
    gate, up, down = tp.make_weights(lambda s: (torch.randn(s) / 10).to(torch.bfloat16).contiguous())
    moe = tp.build_partial_moe(gate, up, down, ci)
    return moe, (gate, up, down)


class _Buffers:
    """Fixed buffers a site points at (as staging does in prism)."""

    def __init__(self, qlen=1, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.qlen = torch.tensor([qlen], dtype=torch.int32)
        self.ids = torch.stack([torch.randperm(tp.expert_num, generator=g)[: tp.num_experts_per_tok]
                                for _ in range(qlen)]).contiguous()
        self.x = (torch.randn(qlen, tp.hidden_size, generator=g) / 4).to(torch.bfloat16).contiguous()
        self.act = (torch.randn(qlen, tp.num_experts_per_tok, tp.intermediate_size, generator=g) / 4) \
            .to(torch.bfloat16).contiguous()
        self.gu = torch.full((qlen, tp.num_experts_per_tok, 2 * tp.intermediate_size), 777.0,
                             dtype=torch.bfloat16).contiguous()
        self.dn = torch.full((qlen, tp.num_experts_per_tok, tp.hidden_size), 777.0,
                             dtype=torch.bfloat16).contiguous()

    def gu_task(self, moe):
        return moe.forward_gateup_partial_task(self.qlen.data_ptr(), tp.num_experts_per_tok, self.ids.data_ptr(),
                                               self.x.data_ptr(), self.gu.data_ptr(), 0)

    def dn_task(self, moe):
        return moe.forward_down_partial_task(self.qlen.data_ptr(), tp.num_experts_per_tok, self.ids.data_ptr(),
                                             self.act.data_ptr(), self.dn.data_ptr(), 0)

    def refill(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.ids.copy_(torch.stack([torch.randperm(tp.expert_num, generator=g)[: tp.num_experts_per_tok]
                                    for _ in range(self.ids.shape[0])]))
        self.x.copy_((torch.randn(self.x.shape, generator=g) / 4).to(torch.bfloat16))
        self.act.copy_((torch.randn(self.act.shape, generator=g) / 4).to(torch.bfloat16))


def _ring(ci, site, timeout_us=5_000_000):
    ci.flag_ring_host(site)
    assert ci.flag_wait_host(site, timeout_us), f"site {site} not answered"


@pytest.mark.parametrize("qlen", [1, 16])
def test_site_matches_direct_call(cpuinfer, qlen):
    moe, _ = _moe(cpuinfer)
    b = _Buffers(qlen)
    site_gu = cpuinfer.flag_register_site([b.gu_task(moe)])
    site_dn = cpuinfer.flag_register_site([b.dn_task(moe)])
    for seed in range(5):
        b.refill(seed)
        _ring(cpuinfer, site_gu)
        _ring(cpuinfer, site_dn)
        ref_gu = tp.run_gateup(moe, b.ids, b.x)
        ref_dn = tp.run_down(moe, b.ids, b.act)
        assert torch.equal(b.gu, ref_gu)
        assert torch.equal(b.dn, ref_dn)
    served, errors, sites = cpuinfer.flag_stats()
    assert (served, errors, sites) == (10, 0, 2)


def test_multi_task_site_and_back_to_back(cpuinfer):
    moe, _ = _moe(cpuinfer, seed=1)
    b = _Buffers(1, seed=1)
    site = cpuinfer.flag_register_site([b.gu_task(moe), b.dn_task(moe)])
    for i in range(200):           # the same site rung back to back: done is reset by every doorbell
        b.refill(100 + i)
        _ring(cpuinfer, site)
        if i % 40 == 0:
            assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))
            assert torch.equal(b.dn, tp.run_down(moe, b.ids, b.act))
    assert cpuinfer.flag_stats()[:2] == (200, 0)


def test_failing_task_still_answers(cpuinfer):
    moe, _ = _moe(cpuinfer, seed=2)
    b = _Buffers(1, seed=2)
    good = cpuinfer.flag_register_site([b.gu_task(moe)])
    b.qlen[0] = 0                                  # qlen out of range: the kt task throws
    _ring(cpuinfer, good)
    served, errors, _ = cpuinfer.flag_stats()
    assert (served, errors) == (1, 1)
    assert "qlen" in cpuinfer.flag_take_error()
    assert cpuinfer.flag_take_error() == ""
    b.qlen[0] = 1                                  # the coordinator keeps serving afterwards
    _ring(cpuinfer, good)
    assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))


def test_idle_backoff_still_answers():
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 1000, 200, False)      # spin 1 ms, then 200 us sleeps
    try:
        moe, _ = _moe(ci, seed=3)
        b = _Buffers(1, seed=3)
        site = ci.flag_register_site([b.gu_task(moe)])
        _ring(ci, site)
        time.sleep(0.05)                           # coordinator is now in its sleep loop
        t0 = time.perf_counter()
        _ring(ci, site)
        assert time.perf_counter() - t0 < 0.1
        assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))
    finally:
        ci.flag_sync_stop()


def test_queue_and_flag_interleave(cpuinfer):
    moe, _ = _moe(cpuinfer, seed=4)
    b = _Buffers(1, seed=4)
    q = _Buffers(1, seed=5)
    site = cpuinfer.flag_register_site([b.gu_task(moe)])
    for i in range(20):
        b.refill(200 + i)
        q.refill(300 + i)
        cpuinfer.submit(q.gu_task(moe))           # eager path: task queue worker
        _ring(cpuinfer, site)                      # coordinator waits for the queue to drain first
        cpuinfer.sync()
        assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))
        assert torch.equal(q.gu, tp.run_gateup(moe, q.ids, q.x))


def test_unregistered_and_host_only_guards(cpuinfer):
    with pytest.raises(RuntimeError, match="not registered"):
        cpuinfer.flag_ring_host(99)
    moe, _ = _moe(cpuinfer, seed=6)
    b = _Buffers(1, seed=6)
    site = cpuinfer.flag_register_site([b.gu_task(moe)])
    with pytest.raises(RuntimeError, match="host-only"):
        cpuinfer.flag_signal(0, site)
    with pytest.raises(RuntimeError, match="host-only"):
        cpuinfer.flag_wait(0, site)


def test_restart_and_double_start():
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 1000, 50, False)
    with pytest.raises(RuntimeError, match="already started"):
        ci.flag_sync_start(-1, 1000, 50, False)
    assert ci.flag_sync_running()
    ci.flag_sync_stop()
    assert not ci.flag_sync_running()
    ci.flag_sync_stop()                            # idempotent


def test_watchdog_unblocks_a_stuck_site(monkeypatch):
    """A site that cannot finish within KT_FLAG_TIMEOUT_MS (here: stuck behind a long queue backlog) gets its
    done word written by the watchdog, and the error is counted, so a GPU wait cannot hang forever."""
    monkeypatch.setenv("KT_FLAG_TIMEOUT_MS", "100")
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 20000, 50, False)
    try:
        moe, _ = _moe(ci, seed=7)
        b = _Buffers(1, seed=7)
        q = _Buffers(16, seed=8)
        site = ci.flag_register_site([b.gu_task(moe)])
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.05:
            for _ in range(200):
                ci.submit(q.gu_task(moe))         # backlog: the coordinator waits for the queue to drain
        _ring(ci, site, timeout_us=30_000_000)
        ci.sync()
        assert ci.flag_stats()[1] >= 1
        assert "watchdog" in ci.flag_take_error()
    finally:
        ci.flag_sync_stop()


def test_probe_refuses_host_only_flags_and_stopped_coordinator():
    """The start-up probe never touches CUDA when it cannot run: it returns a reason instead of raising."""
    ci = kt_kernel_ext.CPUInfer(THREADS)
    assert "not started" in ci.flag_probe(100)
    ci.flag_sync_start(-1, 1000, 50, False)
    try:
        assert "host-only" in ci.flag_probe(100)
        sites = ci.flag_stats()[2]
        assert sites == 0                          # the probe registers nothing when it does not run
    finally:
        ci.flag_sync_stop()
    assert not ci.flag_sync_running()


def test_probe_gpu_round_trip():
    """GPU only (not run on CPU machines): the probe passes whenever the v2 memop round trip works, whatever
    the deprecated *_V1 memop attributes read, and the regular signal/wait path still works after it (the
    probe site does not disturb site ids or the words)."""
    torch_cuda = pytest.importorskip("torch").cuda
    if not torch_cuda.is_available():
        pytest.skip("CUDA required")
    torch_cuda.synchronize()
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 20000, 50, True)
    try:
        assert ci.flag_probe(3000) == ""
        assert ci.flag_probe(3000) == ""           # repeatable, reuses its site
        assert ci.flag_stats()[2] == 1
        moe, _ = _moe(ci, seed=9)
        b = _Buffers(1, seed=9)
        site = ci.flag_register_site([b.gu_task(moe)])
        s = torch_cuda.Stream()
        ci.flag_signal(s.cuda_stream, site)
        ci.flag_wait(s.cuda_stream, site)
        s.synchronize()
        assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))
    finally:
        ci.flag_sync_stop()


def test_probe_timeout_is_answered_and_leaves_cuda_usable():
    """GPU only: a probe the coordinator cannot answer in time (it first waits for a long queue backlog) fails
    with the timeout reason and the device attributes; the host answers the doorbell, so the probe stream
    drains (no leaked words), the CUDA context stays usable, and the same coordinator then passes the probe
    and serves GPU round trips again."""
    torch_cuda = pytest.importorskip("torch").cuda
    if not torch_cuda.is_available():
        pytest.skip("CUDA required")
    torch_cuda.synchronize()
    ci = kt_kernel_ext.CPUInfer(THREADS)
    ci.flag_sync_start(-1, 20000, 50, True)
    try:
        moe, _ = _moe(ci, seed=10)
        q = _Buffers(16, seed=11)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.05:
            for _ in range(200):
                ci.submit(q.gu_task(moe))         # backlog: the coordinator waits for the queue to drain
        why = ci.flag_probe(5)
        ci.sync()
        assert "did not complete within 5 ms" in why, why
        assert "leaked" not in why and "sticky" not in why, why
        assert "CAN_USE_STREAM_MEM_OPS_V1(92)=" in why, why
        x = torch.arange(1024, device="cuda", dtype=torch.float32)
        assert float((x * 2).sum()) == 1047552.0  # the context is not poisoned
        torch_cuda.synchronize()
        assert ci.flag_probe(3000) == ""
        b = _Buffers(1, seed=12)
        site = ci.flag_register_site([b.gu_task(moe)])
        s = torch_cuda.Stream()
        ci.flag_signal(s.cuda_stream, site)
        ci.flag_wait(s.cuda_stream, site)
        s.synchronize()
        assert torch.equal(b.gu, tp.run_gateup(moe, b.ids, b.x))
        assert ci.flag_stats()[1] == 0
    finally:
        ci.flag_sync_stop()
