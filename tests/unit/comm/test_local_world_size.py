# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest

import deepspeed.comm as dist
from deepspeed.comm import comm as comm_module
from deepspeed.comm.utils import get_local_world_size_from_launcher

LAUNCHER_VARS = ("LOCAL_SIZE", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE")


@pytest.fixture(autouse=True)
def clean_launcher_env(monkeypatch):
    for var in LAUNCHER_VARS:
        monkeypatch.delenv(var, raising=False)


def test_launcher_returns_none_when_unset():
    assert get_local_world_size_from_launcher() is None


@pytest.mark.parametrize("var", LAUNCHER_VARS)
def test_launcher_reads_each_variable(monkeypatch, var):
    monkeypatch.setenv(var, "4")
    assert get_local_world_size_from_launcher() == 4


def test_launcher_precedence(monkeypatch):
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert get_local_world_size_from_launcher() == 4
    monkeypatch.setenv("LOCAL_SIZE", "8")
    assert get_local_world_size_from_launcher() == 8


@pytest.mark.parametrize("bad", ["", "abc", "0", "-2"])
def test_launcher_skips_invalid_values(monkeypatch, bad):
    monkeypatch.setenv("LOCAL_SIZE", bad)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert get_local_world_size_from_launcher() == 2


def test_launcher_all_invalid_returns_none(monkeypatch):
    monkeypatch.setenv("LOCAL_SIZE", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "abc")
    assert get_local_world_size_from_launcher() is None


def test_get_local_world_size_prefers_launcher(monkeypatch):
    monkeypatch.setenv("LOCAL_SIZE", "4")
    assert dist.get_local_world_size() == 4


def test_get_local_world_size_falls_back_to_world_size(monkeypatch):

    class FakeBackend:

        def is_initialized(self):
            return True

        def get_world_size(self, group=None):
            return 6

    monkeypatch.setattr(comm_module, "cdb", FakeBackend())
    assert dist.get_local_world_size() == 6


def test_get_local_world_size_falls_back_to_device_count(monkeypatch):

    class FakeAccelerator:

        def device_count(self):
            return 3

    monkeypatch.setattr(comm_module, "cdb", None)
    monkeypatch.setattr(comm_module, "get_accelerator", lambda: FakeAccelerator())
    assert dist.get_local_world_size() == 3


def test_get_local_world_size_defaults_to_one(monkeypatch):

    def no_accelerator():
        raise RuntimeError("no accelerator")

    monkeypatch.setattr(comm_module, "cdb", None)
    monkeypatch.setattr(comm_module, "get_accelerator", no_accelerator)
    assert dist.get_local_world_size() == 1
