# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from deepspeed.checkpoint import autoep_universal, ds_to_universal

INIT_SECONDS = 1.5


def _slow_initializer(marker_dir):
    time.sleep(INIT_SECONDS)
    open(os.path.join(marker_dir, f"initialized-{os.getpid()}"), "w").close()


def _failing_initializer():
    raise RuntimeError("cannot start")


def _unwinding_initializer():
    autoep_universal._exit_on_sigterm()


def _hold_until_terminated(marker_dir):
    try:
        open(os.path.join(marker_dir, "started"), "w").close()
        time.sleep(60)
    finally:
        open(os.path.join(marker_dir, "unwound"), "w").close()


def _prestart(monkeypatch, num_workers, initializer, initargs=()):
    ctx = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(num_workers, mp_context=ctx, initializer=initializer, initargs=initargs)
    for _ in range(num_workers):  # the executor starts a worker for each task that finds none idle
        pool.submit(int)
    monkeypatch.setattr(autoep_universal, "_PRESTARTED", (pool, ctx.Barrier(num_workers), num_workers, None))
    return pool


class TestStopPrestarted:

    def test_workers_finish_their_initializer_before_the_pool_is_stopped(self, tmp_path, monkeypatch):
        pool = _prestart(monkeypatch, 3, _slow_initializer, (str(tmp_path), ))

        autoep_universal._stop_prestarted()

        assert autoep_universal._PRESTARTED is None
        with pytest.raises(RuntimeError, match="shutdown"):  # the pool was shut down, not just forgotten
            pool.submit(int)
        assert len(list(tmp_path.glob("initialized-*"))) == 3

    def test_a_pool_whose_workers_cannot_start_is_stopped_promptly(self, monkeypatch):
        pool = _prestart(monkeypatch, 3, _failing_initializer)
        time.sleep(1)
        processes = list(pool._processes.values())
        assert processes

        t0 = time.monotonic()
        autoep_universal._stop_prestarted()

        assert time.monotonic() - t0 < 30
        assert autoep_universal._PRESTARTED is None
        assert not any(p.is_alive() for p in processes)
        with pytest.raises(BrokenProcessPool):
            pool.submit(int)

    def test_a_conversion_that_fails_before_stage_2_6_stops_the_pool(self, tmp_path, monkeypatch):
        pool = _prestart(monkeypatch, 1, _slow_initializer, (str(tmp_path), ))

        def fail(args):
            raise RuntimeError("stage 1 failed")

        monkeypatch.setattr(ds_to_universal, "_convert", fail)
        with pytest.raises(RuntimeError, match="stage 1 failed"):
            ds_to_universal.main(None)

        assert autoep_universal._PRESTARTED is None
        with pytest.raises(RuntimeError, match="shutdown"):
            pool.submit(int)


class TestTerminatedWorkersUnwind:

    def test_terminate_runs_the_finally_blocks_of_a_running_task(self, tmp_path):
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(1, initializer=_unwinding_initializer)
        pool.apply_async(_hold_until_terminated, (str(tmp_path), ))
        deadline = time.monotonic() + 60
        while not (tmp_path / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.1)

        pool.terminate()
        pool.join()

        assert (tmp_path / "unwound").exists()

    def test_a_dead_peer_does_not_keep_the_executor_waiting_for_the_others(self, tmp_path):
        """The executor terminates the other workers when one dies and then joins them; the SIGTERM handler that
        unwinds a worker must not leave one behind. The pool is warm, as a phased pool is when its tasks start."""
        ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(2, mp_context=ctx, initializer=_unwinding_initializer)
        for future in [pool.submit(int), pool.submit(int)]:
            future.result(timeout=120)
        pool.submit(_hold_until_terminated, str(tmp_path))
        deadline = time.monotonic() + 60
        while not (tmp_path / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.1)

        with pytest.raises(BrokenProcessPool):
            pool.submit(os._exit, 1).result(timeout=30)
        t0 = time.monotonic()
        pool.shutdown(wait=True)

        assert time.monotonic() - t0 < 30
        assert (tmp_path / "unwound").exists()
