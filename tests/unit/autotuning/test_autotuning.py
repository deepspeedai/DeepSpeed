# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import pytest
from unit.simple_model import create_config_from_dict
from deepspeed.launcher import runner as dsrun
from deepspeed.autotuning.autotuner import Autotuner
from deepspeed.autotuning.scheduler import ResourceManager, Reservation, run_experiment
from deepspeed.autotuning.utils import get_val_by_key, set_val_by_key

RUN_OPTION = 'run'
TUNE_OPTION = 'tune'


def test_command_line():
    '''Validate handling of command line arguments'''
    for opt in [RUN_OPTION, TUNE_OPTION]:
        dsrun.parse_args(args=f"--num_nodes 1 --num_gpus 1 --autotuning {opt} foo.py".split())

    for error_opts in [
            "--autotuning --num_nodes 1 --num_gpus 1 foo.py".split(),
            "--autotuning test --num_nodes 1 -- num_gpus 1 foo.py".split(), "--autotuning".split()
    ]:
        with pytest.raises(SystemExit):
            dsrun.parse_args(args=error_opts)


@pytest.mark.parametrize("arg_mappings",
                        [
                            None,
                            {
                            },
                            {
                                "train_micro_batch_size_per_gpu": "--per_device_train_batch_size"
                            },
                            {
                                "train_micro_batch_size_per_gpu": "--per_device_train_batch_size",
                                "gradient_accumulation_steps": "--gradient_accumulation_steps"
                            },
                            {
                                "train_batch_size": "-tbs"
                            }
                        ]) # yapf: disable
def test_resource_manager_arg_mappings(arg_mappings):
    rm = ResourceManager(args=None,
                         hosts="worker-0, worker-1",
                         num_gpus_per_node=4,
                         results_dir=None,
                         exps_dir=None,
                         arg_mappings=arg_mappings)

    if arg_mappings is not None:
        for k, v in arg_mappings.items():
            assert k.strip() in rm.arg_mappings.keys()
            assert arg_mappings[k.strip()].strip() == rm.arg_mappings[k.strip()]


@pytest.mark.parametrize("active_resources",
                        [
                           {"worker-0": [0, 1, 2, 3]},
                           {"worker-0": [0, 1, 2, 3], "worker-1": [0, 1, 2, 3]},
                           {"worker-0": [0], "worker-1": [0, 1, 2], "worker-2": [0, 1, 2]},
                           {"worker-0": [0, 1], "worker-2": [4, 5]}
                        ]
                        ) # yapf: disable
def test_autotuner_resources(tmpdir, active_resources):
    config_dict = {"autotuning": {"enabled": True, "exps_dir": os.path.join(tmpdir, 'exps_dir'), "arg_mappings": {}}}
    config_path = create_config_from_dict(tmpdir, config_dict)
    args = dsrun.parse_args(args=f'--autotuning {TUNE_OPTION} foo.py --deepspeed_config {config_path}'.split())
    tuner = Autotuner(args=args, active_resources=active_resources)

    expected_num_nodes = len(list(active_resources.keys()))
    assert expected_num_nodes == tuner.exp_num_nodes

    expected_num_gpus = min([len(v) for v in active_resources.values()])
    assert expected_num_gpus == tuner.exp_num_gpus


def test_get_best_space_record_ignores_runs_without_a_metric(tmpdir):
    # A run that fails to produce a metric (e.g. OOM) is recorded with metric_val=None.
    # get_best_space_record used to crash with "TypeError: '>' not supported between
    # instances of 'NoneType' and 'NoneType'" whenever every run in a space had no
    # metric, discarding all previously gathered results for the whole tuning run.
    config_dict = {"autotuning": {"enabled": True, "exps_dir": os.path.join(tmpdir, 'exps_dir'), "arg_mappings": {}}}
    config_path = create_config_from_dict(tmpdir, config_dict)
    args = dsrun.parse_args(args=f'--autotuning {TUNE_OPTION} foo.py --deepspeed_config {config_path}'.split())
    tuner = Autotuner(args=args, active_resources={"worker-0": [0, 1]})

    tuner.update_records("z0_space", {"name": "exp1"}, None, 1)
    tuner.update_records("z0_space", {"name": "exp2"}, None, 1)
    # tune_space's callers already fall back to a default when this is None,
    # so returning None here (instead of a record carrying a None metric) must
    # stay a safe, handled outcome rather than a new crash.
    assert tuner.get_best_space_record("z0_space") is None

    tuner.update_records("z0_space", {"name": "exp3"}, 3.5, 1)
    best = tuner.get_best_space_record("z0_space")
    assert best[0]["name"] == "exp3"
    assert best[1] == 3.5
    assert best[2] == 3


def test_get_val_by_key_searches_all_nested_subdicts():
    # get_val_by_key must mirror its sibling set_val_by_key: both walk every
    # nested subdict, not just the first one. Here 'device' lives in the SECOND
    # top-level subdict, so the old first-subdict-only search returned None.
    exp = {"optimizer": {"type": "Adam"}, "zero_optimization": {"offload_optimizer": {"device": "cpu"}}}
    assert get_val_by_key(exp, "device") == "cpu"

    # A genuinely absent key still returns None (no false positives).
    assert get_val_by_key(exp, "missing_key") is None

    # A key in the first subdict is unaffected.
    assert get_val_by_key(exp, "type") == "Adam"

    # The getter agrees with the setter, which already reaches this field.
    set_val_by_key(exp, "device", "nvme")
    assert get_val_by_key(exp, "device") == "nvme"


def test_run_job_does_not_mutate_shared_user_args_and_handles_falsy_and_trailing_values(tmpdir):
    from types import SimpleNamespace
    from unittest.mock import patch

    args = SimpleNamespace(master_port=29500,
                           user_script="train.py",
                           user_args=["--deepspeed_config", "ds.json", "--zero_stage", "1", "--extra"])
    rm = ResourceManager(args=args,
                         hosts=["worker-0"],
                         num_gpus_per_node=2,
                         results_dir=str(tmpdir),
                         exps_dir=str(tmpdir),
                         arg_mappings={
                             "zero_stage": "--zero_stage",
                             "weight_decay": "--extra",
                         })

    launched = []

    class _DummyThread:

        def __init__(self, target, args):
            self._args = args

        def start(self):
            launched.append(list(self._args[3]))

    with patch("deepspeed.autotuning.scheduler.threading.Thread", _DummyThread):
        res = [Reservation(rm.nodes[0], [0])]
        rm.run_job({"exp_id": 0, "name": "exp0", "zero_stage": 2, "weight_decay": 0}, res)
        rm.run_job({"exp_id": 1, "name": "exp1", "zero_stage": 0}, res)

    # Each job must receive its own copy without mutating self.args.user_args,
    # falsy numeric values like 0 must be written, and a trailing flag must append cleanly.
    assert args.user_args == ["--deepspeed_config", "ds.json", "--zero_stage", "1", "--extra"]
    assert launched[0] == ["--deepspeed_config", "ds.json", "--zero_stage", "2", "--extra", "0"]
    assert launched[1] == ["--deepspeed_config", "ds.json", "--zero_stage", "0", "--extra"]


def test_run_experiment_handles_missing_or_trailing_deepspeed_flag(tmpdir):
    from unittest.mock import patch

    class _Node:

        def __init__(self):
            self.host = "worker-0"

    # Neither --deepspeed_config nor --deepspeed present: must not crash with UnboundLocalError.
    exp_no_flag = {
        "exp_id": 0,
        "name": "exp0",
        "result_dir": os.path.join(str(tmpdir), "exp0"),
        "hostfile": "hostfile",
        "master_port": 29500,
        "ds_config": {},
    }
    orig_args = ["--epochs", "1"]
    with patch("deepspeed.autotuning.scheduler.subprocess.Popen") as mock_popen, \
         patch("deepspeed.autotuning.scheduler.clean_up"):
        mock_popen.return_value.wait.return_value = 0
        run_experiment(exp_no_flag, [Reservation(_Node(), [0])], "train.py", orig_args)
    assert orig_args == ["--epochs", "1"]
    assert exp_no_flag["user_args"] == ["--epochs", "1"]

    # Trailing --deepspeed_config with no value must raise AssertionError rather than IndexError.
    exp_trailing = {
        "exp_id": 1,
        "name": "exp1",
        "result_dir": os.path.join(str(tmpdir), "exp1"),
        "hostfile": "hostfile",
        "master_port": 29501,
        "ds_config": {},
    }
    with pytest.raises(AssertionError, match="no ds_config file specified"):
        run_experiment(exp_trailing, [Reservation(_Node(), [0])], "train.py", ["--deepspeed_config"])


def test_parse_results_empty_and_experiment_check_progress_update(tmpdir):
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    rm = ResourceManager(args=SimpleNamespace(master_port=29500, user_script="train.py", user_args=[]),
                         hosts=["worker-0"],
                         num_gpus_per_node=2,
                         results_dir=str(tmpdir),
                         exps_dir=str(tmpdir),
                         arg_mappings=None)
    assert rm.parse_results("throughput") == (None, None)

    updates = []

    class _FakePbar:

        def update(self, n=1):
            updates.append(n)

    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()
    for exp_id in (0, 1):
        exp_dir = os.path.join(str(tmpdir), f"exp_{exp_id}")
        os.makedirs(exp_dir, exist_ok=True)
        open(os.path.join(exp_dir, "stderr.log"), "w").close()
        rm.running_experiments[exp_id] = (done, {
            "exp_id": exp_id,
            "name": f"exp_{exp_id}",
            "result_dir": exp_dir
        }, [], 0.0)

    with patch("deepspeed.autotuning.scheduler.time.sleep"):
        rm.experiment_check(_FakePbar())

    assert updates == [1, 1]
