import importlib.util
import sys
import types
from pathlib import Path

import torch


def _load_lr_schedules(monkeypatch):
    try:
        from deepspeed.runtime import lr_schedules as mod

        return mod
    except ImportError:
        pass

    root = Path(__file__).resolve().parents[3]
    fake_ds = types.ModuleType("deepspeed")
    fake_ds.__path__ = [str(root / "deepspeed")]
    fake_utils = types.ModuleType("deepspeed.utils")
    fake_utils.logger = types.SimpleNamespace(warning=lambda *a, **kw: None, info=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "deepspeed", fake_ds)
    monkeypatch.setitem(sys.modules, "deepspeed.utils", fake_utils)

    spec = importlib.util.spec_from_file_location(
        "deepspeed.runtime.lr_schedules",
        root / "deepspeed" / "runtime" / "lr_schedules.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_warmup_cosine_lr_initializes_last_lr_on_resume(monkeypatch):
    mod = _load_lr_schedules(monkeypatch)
    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=0.1)
    sched = mod.WarmupCosineLR(opt, total_num_steps=10, warmup_num_steps=4, last_batch_iteration=2)
    assert sched.get_last_lr() == [0.1]


def test_warmup_cosine_lr_load_state_dict_restores_lr(monkeypatch):
    mod = _load_lr_schedules(monkeypatch)
    p1 = torch.nn.Parameter(torch.zeros(2))
    opt1 = torch.optim.SGD([p1], lr=0.1)
    sched1 = mod.WarmupCosineLR(opt1, total_num_steps=10, warmup_num_steps=4)
    for _ in range(5):
        sched1.step()
    sd = sched1.state_dict()

    p2 = torch.nn.Parameter(torch.zeros(2))
    opt2 = torch.optim.SGD([p2], lr=0.1)
    sched2 = mod.WarmupCosineLR(opt2, total_num_steps=10, warmup_num_steps=4)
    sched2.load_state_dict(sd)
    assert sched2.get_last_lr() == sched1.get_last_lr()
