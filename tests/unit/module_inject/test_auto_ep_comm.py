# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import ast
import functools
import gc
import inspect
import itertools
import os
import textwrap
import sys
import unittest

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace
from unittest import mock

from deepspeed.module_inject.auto_ep_comm import (COMM_BACKEND, DEEPEP_BACKEND, SUPPORTED_DTYPES, _conform_rows,
                                                  _DeepEPCombine, _DeepEPDispatch, _import_deep_ep, _qps_for_sms,
                                                  assert_dtype_supported, destroy_exchanges, new_exchange_scope,
                                                  shared_exchange)
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject import auto_ep_comm, auto_ep_layer
from deepspeed.module_inject.auto_ep_config import parse_autoep_config, validate_autoep_config
from unit.common import DistributedTest


class TestAutoEPCommBackendSelection(unittest.TestCase):
    """Backend choice lives in the config, alongside the rest of AutoEP."""

    @staticmethod
    def validate(config):
        validate_autoep_config(config, world_size=1, pp_size=1, tp_size=1, sp_size=1)

    def test_defaults_to_the_collective_path(self):
        # A config that asks for nothing must leave existing jobs unchanged.
        config = parse_autoep_config({"enabled": True})

        self.assertEqual(config.comm_backend, COMM_BACKEND)
        self.assertEqual(config.comm_num_sm, 12)
        self.assertEqual(config.comm_qp_margin, 4)

    def test_selects_deepep(self):
        config = parse_autoep_config({"enabled": True, "comm_backend": "deepep"})

        self.assertEqual(config.comm_backend, DEEPEP_BACKEND)

    def test_deepep_requires_an_explicit_capacity(self):
        config = parse_autoep_config({"enabled": True, "comm_backend": "deepep"})

        with self.assertRaises(ValueError) as caught:
            self.validate(config)

        message = str(caught.exception)
        self.assertIn("comm_max_tokens_per_rank", message)
        self.assertIn("train_micro_batch_size_per_gpu", message)

    def test_deepep_accepts_a_configured_capacity(self):
        config = parse_autoep_config({
            "enabled": True,
            "comm_backend": "deepep",
            "comm_max_tokens_per_rank": 4096,
        })

        self.validate(config)

    def test_deepep_accepts_folded_tensor_parallelism(self):
        # AutoEP+AutoTP folding splits the routed assignments between the TP peers; the DeepEP route
        # does that by masking, so the combination is no longer refused.
        config = parse_autoep_config({
            "enabled": True,
            "autoep_size": 2,
            "comm_backend": "deepep",
            "comm_max_tokens_per_rank": 4096,
        })

        validate_autoep_config(config, world_size=4, pp_size=1, tp_size=2, sp_size=1)

    def test_sm_budget_and_qp_margin_are_configurable(self):
        config = parse_autoep_config({"enabled": True, "comm_num_sm": 24, "comm_qp_margin": 8})

        self.assertEqual(config.comm_num_sm, 24)
        self.assertEqual(config.comm_qp_margin, 8)

    def test_rejects_unknown_backend(self):
        # Failing loudly beats silently running the wrong transport.
        config = parse_autoep_config({"enabled": True, "comm_backend": "moonep"})

        with self.assertRaises(ValueError) as caught:
            self.validate(config)
        self.assertIn("moonep", str(caught.exception))

    def test_rejects_a_zero_sm_budget(self):
        # Zero would hand the whole GPU to the collective.
        config = parse_autoep_config({"enabled": True, "comm_num_sm": 0})

        with self.assertRaises(ValueError):
            self.validate(config)

    def test_rejects_a_negative_qp_margin(self):
        config = parse_autoep_config({"enabled": True, "comm_qp_margin": -1})

        with self.assertRaises(ValueError):
            self.validate(config)

    def test_queue_pairs_leave_room_for_the_control_path(self):
        # DeepEP's own default exhausts the QPs that ZeRO and the
        # data-parallel groups have already claimed in a training step.
        self.assertEqual(_qps_for_sms(12, 4), 16)


class TestDtypeGuard(unittest.TestCase):
    """DeepEP's dispatch kernel takes bfloat16 rows and nothing else."""

    def test_rejects_fp16(self):
        with self.assertRaises(TypeError) as caught:
            assert_dtype_supported(torch.float16)
        self.assertIn("bfloat16", str(caught.exception))

    def test_rejects_fp32(self):
        # Not a near miss: the kernel asserts on it, and the buffer is sized in
        # bfloat16 elements, so fp32 rows would not fit the capacity either.
        with self.assertRaises(TypeError) as caught:
            assert_dtype_supported(torch.float32)
        self.assertIn("bfloat16", str(caught.exception))

    def test_accepts_bfloat16(self):
        self.assertIsNone(assert_dtype_supported(torch.bfloat16))

    def test_only_bfloat16_is_in_the_supported_set(self):
        self.assertEqual(SUPPORTED_DTYPES, (torch.bfloat16, ))


class TestBufferSharing(unittest.TestCase):
    """One buffer per model and geometry, not one per layer.

    Each buffer reserves fabric resources that nothing reports, and they run
    out: on 32 H100s across four nodes the twenty-eighth construction fails
    inside ncclDevCommCreate, so a 48-layer model cannot start at all. Layers
    of one model agree on every constructor argument, so they can share.
    Layers of two models do not share, whatever they agree on.
    """

    def setUp(self):
        self.built = []
        # Kept from before the patch below replaces the name: the release tests
        # need a real instance, and sharing has to be driven through a stub
        # because a live buffer is collective.
        self.exchange_class = auto_ep_comm.DeepEPExchange
        patch = mock.patch.object(auto_ep_comm, "DeepEPExchange", side_effect=self.build)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(auto_ep_comm._SHARED_EXCHANGES.clear)
        auto_ep_comm._SHARED_EXCHANGES.clear()

    def build(self, **kwargs):
        exchange = mock.Mock(holders=0, **{"kwargs": kwargs})
        self.built.append(exchange)
        return exchange

    @staticmethod
    def geometry(**overrides):
        arguments = {
            "scope": 0,
            "ep_group": "group",
            "num_experts": 128,
            "top_k": 8,
            "hidden_size": 2048,
            "num_max_tokens_per_rank": 1024,
            "num_sms": 12,
            "qp_margin": 4,
        }
        arguments.update(overrides)
        return arguments

    def test_layers_of_one_model_share_one_buffer(self):
        exchanges = [shared_exchange(**self.geometry()) for _ in range(48)]

        self.assertEqual(len(self.built), 1)
        self.assertEqual({id(exchange) for exchange in exchanges}, {id(self.built[0])})
        self.assertEqual(self.built[0].holders, 48)

    def test_each_scope_is_new(self):
        # Layers get a scope from whoever converted them; a layer built on its
        # own must not fall into a shared default.
        self.assertNotEqual(new_exchange_scope(), new_exchange_scope())

    def test_two_models_do_not_share_a_buffer(self):
        # Identical geometry on one group, so only the scope keeps them apart.
        # Two engines are driven independently: an actor and a frozen
        # reference model in a reinforcement-learning loop need not reach
        # their MoE layers in any fixed order relative to each other, and one
        # DeepEP communication context between them would make that order
        # matter.
        first = shared_exchange(**self.geometry(scope=0))
        second = shared_exchange(**self.geometry(scope=1))

        self.assertEqual(len(self.built), 2)
        self.assertIsNot(first, second)
        self.assertEqual(first.holders, 1)
        self.assertEqual(second.holders, 1)

    def test_a_different_geometry_gets_its_own_buffer(self):
        # Not a micro-optimization: every argument in the key either sizes the
        # buffer or is passed to dispatch, so sharing across a mismatch would
        # drive one buffer two ways.
        for field, value in (("ep_group", "other"), ("num_experts", 64), ("top_k", 4), ("hidden_size", 4096),
                             ("num_max_tokens_per_rank", 2048), ("num_sms", 8), ("qp_margin", 2)):
            # "scope" is deliberately not in this list: it is not part of the
            # geometry, and test_two_models_do_not_share_a_buffer covers it.
            with self.subTest(field=field):
                auto_ep_comm._SHARED_EXCHANGES.clear()
                self.built.clear()
                shared_exchange(**self.geometry())
                shared_exchange(**self.geometry(**{field: value}))
                self.assertEqual(len(self.built), 2)

    def test_the_buffer_survives_until_its_last_holder_releases(self):
        exchange = self.exchange_class.__new__(self.exchange_class)
        exchange.buffer = mock.Mock()
        exchange.key = "key"
        exchange.holders = 3
        exchange.destroyed = False
        auto_ep_comm._SHARED_EXCHANGES["key"] = exchange

        exchange.release()
        exchange.release()
        exchange.buffer.destroy.assert_not_called()

        exchange.release()
        exchange.buffer.destroy.assert_called_once_with()
        self.assertNotIn("key", auto_ep_comm._SHARED_EXCHANGES)

    def test_a_destroyed_buffer_is_not_handed_out_again(self):
        # destroy() can be called directly, past the holder count. Leaving the
        # entry behind would hand the next layer a buffer DeepEP has reclaimed.
        exchange = self.exchange_class.__new__(self.exchange_class)
        exchange.buffer = mock.Mock()
        exchange.key = "key"
        exchange.holders = 5
        exchange.destroyed = False
        auto_ep_comm._SHARED_EXCHANGES["key"] = exchange

        exchange.destroy()

        self.assertEqual(exchange.holders, 0)
        self.assertNotIn("key", auto_ep_comm._SHARED_EXCHANGES)
        exchange.destroy()
        exchange.buffer.destroy.assert_called_once_with()


class TestTeardownScope(unittest.TestCase):
    """Teardown belongs to one engine's module, not to the whole process."""

    def test_only_the_given_module_tree_is_released(self):
        # Several engines can exist at once, and buffers are built with
        # explicitly_destroy: freeing another engine's would leave it dispatching
        # into memory DeepEP has already reclaimed.
        mine, theirs = mock.Mock(), mock.Mock()
        owned, foreign = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        owned._deepep_exchange = mine
        foreign._deepep_exchange = theirs

        destroy_exchanges(torch.nn.Sequential(owned))

        mine.release.assert_called_once_with()
        theirs.release.assert_not_called()
        self.assertIsNone(owned._deepep_exchange)
        self.assertIs(foreign._deepep_exchange, theirs)

    def test_a_module_without_layers_is_a_no_op(self):
        destroy_exchanges(torch.nn.Linear(2, 2))


class TestDeepEPPreflight(unittest.TestCase):
    """Opting in on an unsuitable machine should say what is missing."""

    def test_missing_package_names_its_requirements(self):
        with mock.patch.dict(sys.modules, {"deep_ep": None}):
            with self.assertRaises(ImportError) as caught:
                _import_deep_ep()
        message = str(caught.exception)
        self.assertIn("2.30.4", message)
        self.assertIn("comm_backend", message)

    def test_old_torch_nccl_warns_but_does_not_block(self):
        # torch reports the NCCL it bundles, which DeepEP need not be using;
        # DeepEP has been measured working while torch reported 2.28.9, so this
        # signal must not stop a run.
        module = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"deep_ep": module}):
            with mock.patch("deepspeed.module_inject.auto_ep_comm._nccl_version", return_value=(2, 28, 9)):
                with mock.patch("deepspeed.module_inject.auto_ep_comm.logger") as log:
                    self.assertIs(_import_deep_ep(), module)
        message = log.warning.call_args[0][0]
        self.assertIn("2.28.9", message)
        self.assertIn("2.30.4", message)

    def test_new_enough_nccl_passes(self):
        module = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"deep_ep": module}):
            with mock.patch("deepspeed.module_inject.auto_ep_comm._nccl_version", return_value=(2, 30, 4)):
                self.assertIs(_import_deep_ep(), module)

    def test_unknown_nccl_version_does_not_block(self):
        # Failing to detect a version is not evidence of an unusable one.
        module = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"deep_ep": module}):
            with mock.patch("deepspeed.module_inject.auto_ep_comm._nccl_version", return_value=None):
                self.assertIs(_import_deep_ep(), module)


class TestGradientConformance(unittest.TestCase):
    """Autograd checks a gradient against the exact input it belongs to."""

    def test_trims_a_longer_buffer(self):
        # DeepEP returns buffers sized for the worst case; the rows past the
        # ones that carried tokens hold no gradient.
        grad = torch.ones((10, 4))

        conformed = _conform_rows(grad, (6, 4))

        self.assertEqual(tuple(conformed.shape), (6, 4))
        self.assertTrue(torch.equal(conformed, torch.ones((6, 4))))

    def test_extends_a_shorter_buffer_with_zeros(self):
        grad = torch.ones((3, 4))

        conformed = _conform_rows(grad, (5, 4))

        self.assertEqual(tuple(conformed.shape), (5, 4))
        self.assertTrue(torch.equal(conformed[:3], torch.ones((3, 4))))
        self.assertTrue(torch.equal(conformed[3:], torch.zeros((2, 4))))

    def test_matching_shape_is_passed_through_untouched(self):
        grad = torch.randn((7, 4))

        self.assertIs(_conform_rows(grad, (7, 4)), grad)

    def test_conforms_a_one_dimensional_weight_buffer(self):
        # Routing weights arrive one per row rather than one per hidden unit,
        # so conforming has to work without a trailing dimension.
        grad = torch.ones(9)

        self.assertEqual(tuple(_conform_rows(grad, (4, )).shape), (4, ))
        self.assertEqual(tuple(_conform_rows(grad, (12, )).shape), (12, ))


def stub_route_layer(**attributes):
    """A stand-in layer with only what _deepep_route reads, and staging off as in a default config."""
    layer = mock.Mock(dw_staging=None, **attributes)
    # The route reaches the experts through this method, so the stub runs the real one.
    layer._run_experts = functools.partial(auto_ep_layer.AutoEPMoELayer._run_experts, layer)
    return layer


class TestRoutingWeightsAreApplied(unittest.TestCase):
    """The layer must apply the routing weights itself.

    DeepEP's combine does not multiply rows by the topk_weights it is given.
    It transports and reduces them separately and returns them as a second
    output, so handing the weights to combine drops them from the result: the
    expert outputs come back summed but unweighted, which trains quietly and
    wrongly.
    """

    BUFFER_ROWS = 32
    ARRIVED_ROWS = 12
    HIDDEN = 8
    LOCAL_EXPERTS = 4
    WEIGHT = 0.25

    def route(self, score_apply, row_weighting_impl="eager"):
        """Drive _deepep_route with a stub exchange, recording what each stage saw."""
        prefix = torch.tensor([3, 6, 9, self.ARRIVED_ROWS], dtype=torch.int64)
        handle = mock.Mock(psum_num_recv_tokens_per_expert=prefix, num_expanded_tokens=self.ARRIVED_ROWS)
        exchange = mock.Mock(last_handle=handle, num_max_tokens_per_rank=1024)

        buffer_rows = torch.ones((self.BUFFER_ROWS, self.HIDDEN))
        buffer_weights = torch.full((self.BUFFER_ROWS, ), self.WEIGHT)
        seen = {}

        def fake_dispatch(_exchange, *_args, **_kwargs):
            return buffer_rows, buffer_weights, exchange

        def fake_combine(_exchange, rows, _handle, **kwargs):
            seen["combine_rows"] = rows
            seen["combine_kwargs"] = kwargs
            return rows

        def fake_experts(rows, counts, _weight_grad_slot=None):
            seen["expert_input"] = rows
            seen["counts"] = counts
            return rows

        layer = stub_route_layer(
            _deepep_exchange=exchange,
            num_local_experts=self.LOCAL_EXPERTS,
            score_apply=score_apply,
            row_weighting_impl=row_weighting_impl,
            overlap_weight_grad=False,
            comm_num_sm=12,
            comm_qp_margin=4,
            experts=fake_experts,
        )

        with mock.patch.object(auto_ep_layer, "deepep_dispatch", fake_dispatch), \
                mock.patch.object(auto_ep_layer, "deepep_combine", fake_combine), \
                mock.patch.object(auto_ep_layer.dist, "all_reduce", lambda *a, **k: None):
            router_output = auto_ep_layer.RouterOutput(
                top_scores=torch.ones((4, 2)),
                selected_experts=torch.zeros((4, 2), dtype=torch.long),
                num_tokens_per_expert=torch.zeros(self.LOCAL_EXPERTS, dtype=torch.long),
            )
            tokens = torch.ones((4, self.HIDDEN), dtype=torch.bfloat16)
            seen["result"] = auto_ep_layer.AutoEPMoELayer._deepep_route(layer, tokens, router_output)
        return seen

    def test_combine_is_never_given_the_weights(self):
        for score_apply in ("pre", "post"):
            with self.subTest(score_apply=score_apply):
                seen = self.route(score_apply)

                self.assertNotIn("topk_weights", seen["combine_kwargs"])

    def test_post_mode_weights_the_expert_output(self):
        seen = self.route("post")

        # The experts saw unscaled rows, and the scaling landed after them.
        self.assertTrue(torch.allclose(seen["expert_input"].float(), torch.ones(1)))
        self.assertTrue(torch.allclose(seen["combine_rows"].float(), torch.full((1, ), self.WEIGHT)))

    def test_pre_mode_weights_the_expert_input(self):
        seen = self.route("pre")

        # Scaling landed before the experts, and is not applied a second time.
        self.assertTrue(torch.allclose(seen["expert_input"].float(), torch.full((1, ), self.WEIGHT)))
        self.assertTrue(torch.allclose(seen["combine_rows"].float(), torch.full((1, ), self.WEIGHT)))

    def test_default_row_weighting_is_the_eager_path(self):
        seen = self.route("post")

        self.assertTrue(torch.equal(seen["combine_rows"], torch.full_like(seen["combine_rows"], self.WEIGHT)))

    def test_fused_row_weighting_uses_the_same_boundaries(self):
        for score_apply, expected_stage in (("pre", "expert_input"), ("post", "combine_rows")):
            with self.subTest(score_apply=score_apply):
                calls = []

                def fake_fused(rows, weights):
                    calls.append((rows, weights))
                    return (rows.float() * weights).to(rows.dtype)

                with mock.patch.object(auto_ep_layer.fused_token_ops, "fused_row_weighting", fake_fused):
                    seen = self.route(score_apply, row_weighting_impl="fused")

                self.assertEqual(len(calls), 1)
                self.assertTrue(torch.allclose(seen[expected_stage].float(), torch.full((1, ), self.WEIGHT)))

    def test_weight_gradient_keeps_flowing_through_fused_row_weighting(self):
        prefix = torch.tensor([2, 4], dtype=torch.int64)
        handle = mock.Mock(psum_num_recv_tokens_per_expert=prefix, num_expanded_tokens=4)
        exchange = mock.Mock(last_handle=handle, num_max_tokens_per_rank=1024)
        received = torch.ones((4, 3), dtype=torch.bfloat16)
        recv_weights = torch.full((4, ), 0.5, dtype=torch.float32, requires_grad=True)

        def fake_dispatch(_exchange, *_args, **_kwargs):
            return received, recv_weights, exchange

        def fake_fused(rows, weights):
            return (rows.float() * weights).to(rows.dtype)

        layer = stub_route_layer(
            _deepep_exchange=exchange,
            num_local_experts=2,
            score_apply="post",
            row_weighting_impl="fused",
            overlap_weight_grad=False,
            comm_num_sm=12,
            comm_qp_margin=4,
            experts=lambda rows, _counts, _slot=None: rows,
        )

        with mock.patch.object(auto_ep_layer, "deepep_dispatch", fake_dispatch), \
                mock.patch.object(auto_ep_layer, "deepep_combine", lambda _exchange, rows, _handle: rows), \
                mock.patch.object(auto_ep_layer.fused_token_ops, "fused_row_weighting", fake_fused):
            router_output = auto_ep_layer.RouterOutput(
                top_scores=torch.ones((2, 2), dtype=torch.float32, requires_grad=True),
                selected_experts=torch.zeros((2, 2), dtype=torch.long),
                num_tokens_per_expert=torch.zeros(2, dtype=torch.long),
            )
            result = auto_ep_layer.AutoEPMoELayer._deepep_route(layer, received, router_output)

        result.float().sum().backward()
        self.assertIsNotNone(recv_weights.grad)
        self.assertTrue(torch.equal(recv_weights.grad, torch.full_like(recv_weights, 3.0)))

    def test_combine_receives_exactly_the_rows_that_arrived(self):
        # Dispatch returns a worst-case buffer while combine reads the rows the
        # handle recorded. Handing it the whole buffer reads past what the
        # handle describes, which does not raise: it faults.
        seen = self.route("post")

        self.assertEqual(seen["expert_input"].shape[0], self.ARRIVED_ROWS)
        self.assertEqual(seen["combine_rows"].shape[0], self.ARRIVED_ROWS)
        self.assertTrue(torch.equal(seen["counts"], torch.tensor([3, 3, 3, 3], dtype=torch.int32)))

    def test_activation_row_weighting_hands_the_weights_to_the_experts(self):
        # The experts apply them inside the activation; nothing scales the expert output afterwards.
        seen = {}

        def experts(rows, counts, weight_grad_slot=None, *, row_weights=None):
            seen["row_weights"] = row_weights
            return rows * 2

        prefix = torch.tensor([3, 6, 9, self.ARRIVED_ROWS], dtype=torch.int64)
        handle = mock.Mock(psum_num_recv_tokens_per_expert=prefix, num_expanded_tokens=self.ARRIVED_ROWS)
        exchange = mock.Mock(last_handle=handle, num_max_tokens_per_rank=1024)
        received = torch.ones((self.BUFFER_ROWS, self.HIDDEN))
        recv_weights = torch.full((self.BUFFER_ROWS, ), self.WEIGHT)
        layer = mock.Mock(_deepep_exchange=exchange,
                          num_local_experts=self.LOCAL_EXPERTS,
                          score_apply="post",
                          row_weighting_impl="activation",
                          overlap_weight_grad=False,
                          comm_num_sm=12,
                          comm_qp_margin=4,
                          experts=experts)
        with mock.patch.object(auto_ep_layer, "deepep_dispatch",
                               lambda *_args, **_kwargs: (received, recv_weights, exchange)), \
                mock.patch.object(auto_ep_layer, "deepep_combine", lambda _exchange, rows, _handle: rows), \
                mock.patch.object(auto_ep_layer, "apply_deepep_row_weights", side_effect=AssertionError("applied")):
            router_output = auto_ep_layer.RouterOutput(
                top_scores=torch.ones((4, 2)),
                selected_experts=torch.zeros((4, 2), dtype=torch.long),
                num_tokens_per_expert=torch.zeros(self.LOCAL_EXPERTS, dtype=torch.long),
            )
            tokens = torch.ones((4, self.HIDDEN), dtype=torch.bfloat16)
            result = auto_ep_layer.AutoEPMoELayer._deepep_route(layer, tokens, router_output)

        self.assertEqual(seen["row_weights"].shape, (self.ARRIVED_ROWS, ))
        self.assertTrue(torch.equal(seen["row_weights"], torch.full((self.ARRIVED_ROWS, ), self.WEIGHT)))
        self.assertTrue(torch.equal(result, torch.full((self.ARRIVED_ROWS, self.HIDDEN), 2.0)))

    def test_a_buffer_of_exactly_the_arrived_rows_is_used_without_slicing(self):
        # A slice would change nothing forward, but its backward zero-fills a
        # buffer-sized gradient and copies the real one into it. Pin that
        # specific profiler event rather than relying on tensor identity.
        generator = torch.Generator().manual_seed(8747)
        for arrived in (0, self.ARRIVED_ROWS):
            capacities = (arrived, arrived + self.BUFFER_ROWS - self.ARRIVED_ROWS)
            cases = itertools.product(capacities, (None, *capacities), ("pre", "post"))
            for buffer_rows, weight_rows, score_apply in cases:
                with self.subTest(arrived=arrived,
                                  buffer_rows=buffer_rows,
                                  weight_rows=weight_rows,
                                  score_apply=score_apply):
                    prefix = torch.arange(1, self.LOCAL_EXPERTS + 1, dtype=torch.int64)
                    prefix = prefix * (arrived // self.LOCAL_EXPERTS)
                    handle = mock.Mock(psum_num_recv_tokens_per_expert=prefix, num_expanded_tokens=arrived)
                    exchange = mock.Mock(last_handle=handle, num_max_tokens_per_rank=1024)
                    received = torch.randn(buffer_rows,
                                           self.HIDDEN,
                                           dtype=torch.bfloat16,
                                           generator=generator,
                                           requires_grad=True)
                    recv_weights = None
                    if weight_rows is not None:
                        recv_weights = torch.rand(weight_rows, generator=generator, requires_grad=True)
                    reference_rows = received.detach().clone().requires_grad_(True)
                    reference_weights = None
                    if recv_weights is not None:
                        reference_weights = recv_weights.detach().clone().requires_grad_(True)

                    # Independent eager oracle for the previous always-sliced route. A nonlinear expert
                    # makes applying weights before versus after the experts observably different.
                    expected = reference_rows[:arrived]
                    weights = None if reference_weights is None else reference_weights[:arrived, None]
                    if weights is not None and score_apply == "pre":
                        expected = (expected.float() * weights).to(expected.dtype)
                    expected = expected.square()
                    if weights is not None and score_apply == "post":
                        expected = (expected.float() * weights).to(expected.dtype)
                    expected.float().sum().backward()

                    def experts(rows, counts):
                        self.assertEqual(rows.shape[0], arrived)
                        expected_counts = torch.full((self.LOCAL_EXPERTS, ),
                                                     arrived // self.LOCAL_EXPERTS,
                                                     dtype=torch.int32)
                        self.assertTrue(torch.equal(counts, expected_counts))
                        return rows.square()

                    layer = stub_route_layer(_deepep_exchange=exchange,
                                             num_local_experts=self.LOCAL_EXPERTS,
                                             score_apply=score_apply,
                                             row_weighting_impl="eager",
                                             overlap_weight_grad=False,
                                             comm_num_sm=12,
                                             comm_qp_margin=4,
                                             experts=experts)
                    with mock.patch.object(auto_ep_layer, "deepep_dispatch",
                                           lambda *_args, **_kwargs: (received, recv_weights, exchange)), \
                            mock.patch.object(auto_ep_layer, "deepep_combine", lambda _exchange, rows, _handle: rows):
                        router_output = auto_ep_layer.RouterOutput(
                            top_scores=torch.ones((4, 2)),
                            selected_experts=torch.zeros((4, 2), dtype=torch.long),
                            num_tokens_per_expert=torch.zeros(self.LOCAL_EXPERTS, dtype=torch.long),
                        )
                        tokens = torch.ones((4, self.HIDDEN), dtype=torch.bfloat16)
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                            actual = auto_ep_layer.AutoEPMoELayer._deepep_route(layer, tokens, router_output)
                            actual.float().sum().backward()

                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(received.grad, reference_rows.grad))
                    self.assertFalse(received.grad[arrived:].any())
                    if recv_weights is not None:
                        self.assertTrue(torch.equal(recv_weights.grad, reference_weights.grad))
                        self.assertFalse(recv_weights.grad[arrived:].any())
                    expected_slices = int(buffer_rows != arrived)
                    if weight_rows is not None:
                        expected_slices += int(weight_rows != arrived)
                    slice_gradients = sum(event.count for event in profile.key_averages()
                                          if event.key == "aten::slice_backward")
                    self.assertEqual(slice_gradients, expected_slices)

    def test_row_count_comes_from_the_handle_not_the_device(self):
        # Reading it off the prefix sum needs a device-to-host synchronisation
        # in front of every layer's GEMM; the handle already holds it as an int.
        source = inspect.getsource(auto_ep_layer.AutoEPMoELayer._deepep_route)

        self.assertIn("arrived = handle.num_expanded_tokens", source)
        self.assertNotIn("psum_num_recv_tokens_per_expert[-1]", source)


class TestDeepEPEarlyRoute(unittest.TestCase):
    """DeepEP must branch before collective-only token preparation."""

    class Router(torch.nn.Module):

        def __init__(self, output):
            super().__init__()
            self.output = output
            self.gate = torch.nn.Linear(4, 2, bias=False)

        def forward(self, *_args):
            return self.output

    @staticmethod
    def layer(ep_size=2, comm_backend=DEEPEP_BACKEND, *, return_router_logits=False):
        layer = object.__new__(auto_ep_layer.AutoEPMoELayer)
        torch.nn.Module.__init__(layer)
        scores = torch.tensor([[0.75, 0.25], [0.6, 0.4]])
        experts = torch.tensor([[1, 0], [1, 0]], dtype=torch.long)
        counts = torch.tensor([2, 2], dtype=torch.int32)
        layer.router = TestDeepEPEarlyRoute.Router((scores, experts, counts))
        layer.expert_bias = None
        layer.register_buffer("tokens_per_expert", torch.zeros_like(counts, dtype=torch.float32))
        layer.combine_impl = "weighted_sum"
        layer._fused_combine_checked = False
        layer.row_weighting_impl = "eager"
        layer.overlap_weight_grad = False
        layer._fused_row_weighting_checked = False
        layer.ep_size = ep_size
        layer.comm_backend = comm_backend
        # Keep the fixture valid when composed with opt-in async split planning.
        layer.async_split_plan = False
        layer._async_split_plan_pending = None
        layer.skip_recompute_combine = False
        layer.top_k = 2
        layer.num_experts = 2
        layer.num_local_experts = 1
        layer.folding_group_handles = None
        layer.score_apply = "post"
        layer.shared_experts = None
        layer.shared_experts_gate = None
        layer.moe_output_shape = "batched"
        layer.return_router_logits = return_router_logits
        layer.router_logits_capture_target = "router"
        layer.router_logits_capture_mode = "raw"
        layer._deepep_replay = auto_ep_comm.DeepEPCheckpointReplay()
        layer._deepep_route = mock.Mock(return_value=torch.ones((2, 4)))
        return layer

    def test_deepep_bypasses_collective_preparation(self):
        layer = self.layer()
        hidden = torch.randn(1, 2, 4)

        with mock.patch.object(auto_ep_layer.torch, "argsort", side_effect=AssertionError("argsort ran")), \
                mock.patch.object(auto_ep_layer, "compute_split_plan",
                                  side_effect=AssertionError("split plan ran")), \
                mock.patch.object(auto_ep_layer, "compute_split_plan_from_expert_indices",
                                  side_effect=AssertionError("folded split plan ran")), \
                mock.patch.object(auto_ep_layer, "apply_scores_before_experts_if_enabled",
                                  side_effect=AssertionError("score application ran")):
            output = auto_ep_layer.AutoEPMoELayer.forward(layer, hidden)

        self.assertEqual(tuple(output.shape), (1, 2, 4))
        tokens, router_output = layer._deepep_route.call_args.args
        self.assertEqual(tuple(tokens.shape), (2, 4))
        self.assertTrue(torch.equal(tokens, hidden.reshape(2, 4)))
        self.assertTrue(torch.equal(router_output.selected_experts, torch.tensor([[1, 0], [1, 0]])))
        self.assertTrue(torch.equal(layer.tokens_per_expert, torch.tensor([2.0, 2.0])))

    def test_fused_row_weighting_fails_before_the_router_when_unsupported(self):
        layer = self.layer()
        layer.row_weighting_impl = "fused"

        with self.assertRaisesRegex(RuntimeError, 'row_weighting_impl="fused"'):
            auto_ep_layer.AutoEPMoELayer.forward(layer, torch.randn(1, 2, 4))
        layer._deepep_route.assert_not_called()

    def test_standard_comm_and_ep1_keep_the_existing_path(self):
        for ep_size, backend in ((2, COMM_BACKEND), (1, DEEPEP_BACKEND)):
            with self.subTest(ep_size=ep_size, backend=backend):
                layer = self.layer(ep_size=ep_size, comm_backend=backend)
                with mock.patch.object(auto_ep_layer.torch, "argsort", side_effect=RuntimeError("sort reached")):
                    with self.assertRaisesRegex(RuntimeError, "sort reached"):
                        auto_ep_layer.AutoEPMoELayer.forward(layer, torch.randn(1, 2, 4))
                layer._deepep_route.assert_not_called()

    def test_shared_tail_and_router_logits_are_preserved(self):
        layer = self.layer(return_router_logits=True)
        layer.moe_output_shape = "flat"
        layer.shared_experts = mock.Mock(side_effect=lambda x: x * 2)
        hidden = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
        expected_logits = torch.nn.functional.linear(hidden.reshape(2, 4), layer.router.gate.weight)

        output, logits = auto_ep_layer.AutoEPMoELayer.forward(layer, hidden)

        self.assertEqual(tuple(output.shape), (2, 4))
        self.assertTrue(torch.equal(output, torch.ones_like(output) + hidden.reshape(2, 4) * 2))
        torch.testing.assert_close(logits, expected_logits)
        layer.shared_experts.assert_called_once()


class TestBufferLifecycle(unittest.TestCase):
    """The statically sized buffer never makes a rank-local resize decision."""

    def test_the_route_does_not_synchronize_capacity(self):
        source = inspect.getsource(auto_ep_layer.AutoEPMoELayer._deepep_route)

        self.assertNotIn("all_reduce", source)
        self.assertNotIn("_agree_deepep_capacity", source)

    def test_outgrowing_the_buffer_names_the_remedy(self):
        exchange = mock.Mock(num_max_tokens_per_rank=512)
        layer = mock.Mock(_deepep_exchange=exchange)

        with mock.patch.object(auto_ep_layer.dist, "all_reduce", lambda *a, **k: None):
            router_output = auto_ep_layer.RouterOutput(
                top_scores=torch.ones((600, 1)),
                selected_experts=torch.zeros((600, 1), dtype=torch.long),
                num_tokens_per_expert=torch.zeros(4, dtype=torch.long),
            )
            with self.assertRaises(RuntimeError) as caught:
                auto_ep_layer.AutoEPMoELayer._deepep_route(layer, torch.ones((600, 8), dtype=torch.bfloat16),
                                                           router_output)

        message = str(caught.exception)
        self.assertIn("comm_max_tokens_per_rank", message)
        self.assertIn("600", message)

    def test_the_configured_capacity_sizes_the_buffer(self):
        layer = TestDeepEPEarlyRoute.layer()
        layer._deepep_exchange = None
        layer.deepep_scope = 0
        layer.ep_group = object()
        layer.hidden_size = 8
        layer.comm_max_tokens_per_rank = 4096
        layer.comm_num_sm = 12
        layer.comm_qp_margin = 4
        tokens = torch.ones((8, 8), dtype=torch.bfloat16)

        def build_exchange(**kwargs):
            barrier.assert_called_once_with(group=layer.ep_group, device_ids=[tokens.device.index])
            return mock.Mock(num_max_tokens_per_rank=4096)

        with mock.patch.object(auto_ep_layer.dist, "barrier") as barrier, \
                mock.patch.object(auto_ep_layer, "shared_exchange", side_effect=build_exchange) as built, \
                mock.patch.object(auto_ep_layer, "deepep_dispatch", side_effect=RuntimeError("stop here")), \
                mock.patch.object(auto_ep_layer.dist, "all_reduce", lambda *a, **k: None):
            router_output = auto_ep_layer.RouterOutput(
                top_scores=torch.ones((8, 1)),
                selected_experts=torch.zeros((8, 1), dtype=torch.long),
                num_tokens_per_expert=torch.zeros(4, dtype=torch.long),
            )
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "stop here"):
                    auto_ep_layer.AutoEPMoELayer._deepep_route(layer, tokens, router_output)

        self.assertEqual(built.call_args.kwargs["num_max_tokens_per_rank"], 4096)
        self.assertEqual(built.call_args.kwargs["scope"], 0)
        built.assert_called_once()
        barrier.assert_called_once_with(group=layer.ep_group, device_ids=[tokens.device.index])


class TestCachedDispatchLayout(unittest.TestCase):
    """A cached dispatch must reproduce the layout its handle was built with.

    DeepEP's cached dispatch takes ``do_expand`` from the caller, defaulting to
    False, rather than from the handle, while combine reads it from the handle.
    The forward dispatch is expanded, so the combine backward, which replays
    that dispatch, has to ask for the expanded layout explicitly or it scatters
    gradient rows into a different layout than the experts produced.
    """

    # The token each of four received rows came from, in DeepEP's source-major and expanded (expert-major) layouts.
    TOKEN_OF_ROW = {False: torch.tensor([0, 1, 0, 2]), True: torch.tensor([1, 0, 2, 0])}

    def exchange(self, buffer):
        exchange = auto_ep_comm.DeepEPExchange.__new__(auto_ep_comm.DeepEPExchange)
        exchange.buffer = buffer
        exchange.num_sms = 12
        return exchange

    def elastic_buffer(self):
        token_of_row = self.TOKEN_OF_ROW

        class ElasticBufferContract:
            """DeepEP's documented behavior: a cached dispatch takes do_expand from its argument, combine from the handle."""

            def dispatch(self, tokens, *, handle, do_expand=False, **kwargs):
                return tokens[token_of_row[do_expand]], None, None, handle, None

            def combine(self, rows, *, handle, **kwargs):
                combined = rows.new_zeros(3, rows.shape[1]).index_add(0, token_of_row[handle.do_expand], rows)
                return combined, None, None

        return ElasticBufferContract()

    def test_the_combine_backward_matches_the_rows_it_combined(self):
        target = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        for expanded in (False, True):
            with self.subTest(expanded=expanded):
                exchange = self.exchange(self.elastic_buffer())
                handle = SimpleNamespace(do_expand=expanded)
                token_of_row = self.TOKEN_OF_ROW[expanded]
                weights = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10)
                expected_weights = torch.nn.Parameter(weights.detach().clone())
                optimizer = torch.optim.SGD([weights], lr=0.01)
                expected_optimizer = torch.optim.SGD([expected_weights], lr=0.01)
                # Two steps, so a gradient scattered into the wrong rows also shows up in the next forward.
                for _ in range(2):
                    rows = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_(True)
                    expected_rows = rows.detach().clone().requires_grad_(True)
                    combined = auto_ep_comm.deepep_combine(exchange, rows * weights, handle)
                    expected = torch.zeros(3, 3).index_add(0, token_of_row, expected_rows * expected_weights)
                    torch.testing.assert_close(combined, expected, rtol=0, atol=0)

                    (combined * target).sum().backward()
                    (expected * target).sum().backward()
                    torch.testing.assert_close(rows.grad, expected_rows.grad, rtol=0, atol=0)
                    torch.testing.assert_close(weights.grad, expected_weights.grad, rtol=0, atol=0)

                    optimizer.step()
                    expected_optimizer.step()
                    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
                    optimizer.zero_grad(set_to_none=True)
                    expected_optimizer.zero_grad(set_to_none=True)

    def test_the_forward_dispatch_records_an_expanded_layout(self):
        exchange = self.exchange(mock.Mock())
        exchange.buffer.dispatch.return_value = (torch.zeros((4, 8)), None, torch.zeros((4, 1)), mock.Mock(), None)
        exchange.deep_ep = mock.Mock(topk_idx_t=torch.int64)
        exchange.num_experts = 4

        exchange.dispatch(torch.ones((2, 8)), torch.zeros((2, 2), dtype=torch.long), torch.ones((2, 2)))

        self.assertIs(exchange.buffer.dispatch.call_args.kwargs["do_expand"], True)


class TestWeightGradOverlap(unittest.TestCase):
    """The dispatch backward sends the experts' input gradient while computing their weight gradients.

    It must produce exactly the serial backward's gradients, start the combine before the weight-gradient GEMMs,
    withhold DeepEP's SMs from those GEMMs only while launching them, and wait before reading the combine.
    """

    TOKENS, TOP_K, EXPERTS, HIDDEN, INTER = 24, 2, 4, 16, 8

    class Buffer:
        """DeepEP's expanded dispatch/combine contract on one rank, with the asynchronous combine."""

        def __init__(self, test, log):
            self.test = test
            self.log = log

        def dispatch(self, tokens, *, topk_idx=None, topk_weights=None, handle=None, do_expand=False, **kwargs):
            test = self.test
            if handle is None:
                slots = [(token, slot) for expert in range(test.EXPERTS)
                         for token, slot in (topk_idx == expert).nonzero().tolist()]
                counts = torch.bincount(topk_idx.flatten(), minlength=test.EXPERTS)
                handle = SimpleNamespace(do_expand=True,
                                         topk_idx=topk_idx.clone(),
                                         token_of_row=torch.tensor([token for token, _ in slots]),
                                         slot_of_row=torch.tensor([slot for _, slot in slots]),
                                         num_expanded_tokens=len(slots),
                                         psum_num_recv_tokens_per_expert=torch.cumsum(counts, 0))
            weights = None if topk_weights is None else topk_weights[handle.token_of_row, handle.slot_of_row]
            return tokens[handle.token_of_row], None, weights, handle, None

        def combine(self, rows, *, handle, topk_weights=None, async_with_compute_stream=False, **kwargs):
            test, log = self.test, self.log
            log.append("combine_async" if async_with_compute_stream else "combine")
            if async_with_compute_stream:
                test.async_combine_settings.append(os.environ.get("EP_AVOID_RECORD_STREAM"))
            combined = rows.new_zeros(test.TOKENS, rows.shape[1]).index_add(0, handle.token_of_row, rows)
            combined_weights = None
            if topk_weights is not None:
                combined_weights = topk_weights.new_zeros(test.TOKENS, test.TOP_K)
                combined_weights[handle.token_of_row, handle.slot_of_row] = topk_weights
            return combined, combined_weights, SimpleNamespace(current_stream_wait=lambda: log.append("wait"))

    def setUp(self):
        try:
            torch._grouped_mm(torch.zeros(4, 16), torch.zeros(1, 16, 8), offs=torch.tensor([4], dtype=torch.int32))
        except (AttributeError, RuntimeError, NotImplementedError):
            self.skipTest("this PyTorch build has no CPU torch._grouped_mm")
        torch.manual_seed(0)
        self.async_combine_settings = []
        self.routing = torch.randint(0, self.EXPERTS - 1, (self.TOKENS, self.TOP_K))  # one expert stays empty
        self.inputs = torch.randn(self.TOKENS, self.HIDDEN)
        self.gate = torch.randn(self.HIDDEN, self.TOP_K)
        self.weights = [
            torch.randn(self.EXPERTS, self.INTER, self.HIDDEN) * 0.3,
            torch.randn(self.EXPERTS, self.HIDDEN, self.INTER) * 0.3,
            torch.randn(self.EXPERTS, self.INTER, self.HIDDEN) * 0.3
        ]
        self.target = torch.randn(self.TOKENS, self.HIDDEN)

    def run_route(self, overlap, gate_up_impl="separate", checkpoint=None, activation_weighting=False):
        from deepspeed.moe.ep_experts import ExpertWeightGradSlot, GroupedExperts

        log = []
        exchange = auto_ep_comm.DeepEPExchange.__new__(auto_ep_comm.DeepEPExchange)
        exchange.buffer = self.Buffer(self, log)
        exchange.deep_ep = SimpleNamespace(topk_idx_t=torch.int64)
        exchange.num_experts, exchange.num_sms, exchange.last_handle = self.EXPERTS, 12, None
        # A form without a Triton kernel, so the CPU route runs wherever Triton is installed.
        experts = GroupedExperts(dim=self.HIDDEN,
                                 hidden_dim=self.INTER,
                                 num_experts=self.EXPERTS,
                                 use_grouped_mm=True,
                                 disable_triton_grouped_mm=True,
                                 activation="geglu_tanh",
                                 gate_up_impl=gate_up_impl)
        with torch.no_grad():
            for name, value in zip(("w1", "w2", "w3"), self.weights):
                getattr(experts, name).copy_(value)
        x = self.inputs.clone().requires_grad_(True)
        gate = self.gate.clone().requires_grad_(True)
        replay = auto_ep_comm.DeepEPCheckpointReplay()

        def route(x, gate):
            scores = torch.softmax(x @ gate, dim=-1)
            slot = ExpertWeightGradSlot() if overlap else None
            expert_weights = (experts.w1, experts.w2, experts.w3) if overlap else ()
            received, recv_weights, _ = auto_ep_comm.deepep_dispatch(exchange,
                                                                     x,
                                                                     self.routing,
                                                                     scores,
                                                                     replay=replay,
                                                                     weight_grad_slot=slot,
                                                                     expert_weights=expert_weights)
            handle = exchange.last_handle
            prefix = handle.psum_num_recv_tokens_per_expert
            counts = torch.diff(prefix, prepend=prefix.new_zeros(1)).to(torch.int32)
            if activation_weighting:
                rows = experts(received, counts, slot, row_weights=recv_weights)
            else:
                rows = experts(received, counts, slot) * recv_weights.reshape(-1, 1)
            return auto_ep_comm.deepep_combine(exchange, rows, handle)

        carveouts = []
        original_run = auto_ep_comm.run_with_sm_carveout

        def recorded_run(num_sms, compute):
            log.append(f"weight_grads_with_{num_sms}_sms_withheld")
            carveouts.append(num_sms)
            return original_run(num_sms, compute)

        with mock.patch.object(auto_ep_comm, "run_with_sm_carveout", recorded_run):
            if checkpoint is None:
                combined = route(x, gate)
            else:
                combined = torch.utils.checkpoint.checkpoint(route, x, gate, use_reentrant=checkpoint == "reentrant")
            (combined * self.target).sum().backward()
        grads = {"output": combined.detach(), "x": x.grad, "gate": gate.grad}
        grads.update({name: getattr(experts, name).grad for name in ("w1", "w2", "w3")})
        return grads, log

    def test_overlap_matches_the_serial_backward_bitwise(self):
        for gate_up_impl in ("separate", "fused"):
            serial, serial_log = self.run_route(False, gate_up_impl)
            for checkpoint_mode in (None, "reentrant", "non_reentrant"):
                with self.subTest(gate_up_impl=gate_up_impl, checkpoint=checkpoint_mode):
                    overlapped, log = self.run_route(True, gate_up_impl, checkpoint_mode)
                    for name, expected in serial.items():
                        torch.testing.assert_close(overlapped[name], expected, rtol=0, atol=0, msg=name)
                    # The backward combine is launched before the weight gradients and read only after them.
                    self.assertEqual(log[-3:], ["combine_async", "weight_grads_with_12_sms_withheld", "wait"])
            self.assertEqual(serial_log, ["combine", "combine"])

    def test_activation_row_gradients_compose_with_async_weight_gradients(self):
        for gate_up_impl in ("separate", "fused"):
            serial, _ = self.run_route(False, gate_up_impl, activation_weighting=True)
            for checkpoint_mode in (None, "reentrant", "non_reentrant"):
                with self.subTest(gate_up_impl=gate_up_impl, checkpoint=checkpoint_mode):
                    overlap, log = self.run_route(True, gate_up_impl, checkpoint_mode, activation_weighting=True)
                    for name, expected in serial.items():
                        torch.testing.assert_close(overlap[name], expected, rtol=0, atol=0, msg=name)
                    self.assertEqual(log[-3:], ["combine_async", "weight_grads_with_12_sms_withheld", "wait"])

    def test_async_combine_keeps_its_tensors_in_the_event(self):
        # Unless EP_AVOID_RECORD_STREAM is set, DeepEP records an asynchronous call's tensors on both streams, and the
        # allocator cannot reuse their blocks until DeepEP's stream catches up. Under non-reentrant checkpointing that
        # ran the overlapped backward out of cached memory on every combine. The setting must be on for the call and
        # must leave the user's own value, set or not, as it was.
        saved = os.environ.pop("EP_AVOID_RECORD_STREAM", None)
        try:
            for user_value in (None, "0"):
                with self.subTest(user_value=user_value):
                    if user_value is not None:
                        os.environ["EP_AVOID_RECORD_STREAM"] = user_value
                    self.async_combine_settings.clear()
                    self.run_route(True, "fused", "non_reentrant")
                    self.assertTrue(self.async_combine_settings)
                    self.assertEqual(set(self.async_combine_settings), {"1"})
                    self.assertEqual(os.environ.get("EP_AVOID_RECORD_STREAM"), user_value)
        finally:
            os.environ.pop("EP_AVOID_RECORD_STREAM", None)
            if saved is not None:
                os.environ["EP_AVOID_RECORD_STREAM"] = saved

    def test_async_combine_setting_is_not_restored_under_another_threads_call(self):
        # Pins a fixed race (#9105 review): the setting is process-wide, so without serialization a call in one thread
        # restored the user's value while another thread's call was still inside DeepEP. Thread B enters while thread A
        # is inside, then reads the setting only after A has left.
        import threading
        saved = os.environ.pop("EP_AVOID_RECORD_STREAM", None)
        a_inside, b_entering, a_left = threading.Event(), threading.Event(), threading.Event()
        seen = {}

        def call_a():
            with auto_ep_comm._event_holds_async_tensors():
                a_inside.set()
                b_entering.wait(timeout=5)
                seen["a"] = os.environ.get("EP_AVOID_RECORD_STREAM")
            a_left.set()

        def call_b():
            a_inside.wait(timeout=5)
            b_entering.set()
            with auto_ep_comm._event_holds_async_tensors():
                a_left.wait(timeout=5)
                seen["b"] = os.environ.get("EP_AVOID_RECORD_STREAM")

        try:
            threads = [threading.Thread(target=call_a), threading.Thread(target=call_b)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            self.assertEqual(seen, {"a": "1", "b": "1"})
            self.assertIsNone(os.environ.get("EP_AVOID_RECORD_STREAM"))
        finally:
            os.environ.pop("EP_AVOID_RECORD_STREAM", None)
            if saved is not None:
                os.environ["EP_AVOID_RECORD_STREAM"] = saved

    def test_async_combine_leaves_the_environment_alone_when_already_set(self):
        # With the setting already on (e.g. from the launcher), no call changes the process environment.
        saved = os.environ.get("EP_AVOID_RECORD_STREAM")
        os.environ["EP_AVOID_RECORD_STREAM"] = "1"
        try:
            # os.environ[...] looks these up on the class, so patch them there.
            environ_type = type(os.environ)
            with mock.patch.object(environ_type, "__setitem__", side_effect=AssertionError("set")), \
                    mock.patch.object(environ_type, "__delitem__", side_effect=AssertionError("deleted")):
                with auto_ep_comm._event_holds_async_tensors():
                    self.assertEqual(os.environ.get("EP_AVOID_RECORD_STREAM"), "1")
            self.assertEqual(os.environ.get("EP_AVOID_RECORD_STREAM"), "1")
        finally:
            os.environ.pop("EP_AVOID_RECORD_STREAM", None)
            if saved is not None:
                os.environ["EP_AVOID_RECORD_STREAM"] = saved

    def test_the_sm_carveout_is_restored(self):
        torch._C._set_sm_carveout_experimental(None)
        seen = []
        result = auto_ep_comm.run_with_sm_carveout(12, lambda: seen.append(torch._C._get_sm_carveout_experimental()))
        self.assertIsNone(result)
        self.assertEqual(seen, [12])
        self.assertIsNone(torch._C._get_sm_carveout_experimental())
        with self.assertRaises(RuntimeError):
            auto_ep_comm.run_with_sm_carveout(12, lambda: (_ for _ in ()).throw(RuntimeError("compute failed")))
        self.assertIsNone(torch._C._get_sm_carveout_experimental())

    def test_failed_weight_gradients_still_wait_for_the_async_combine(self):
        from deepspeed.moe.ep_experts import ExpertWeightGradSlot

        log = []
        exchange = auto_ep_comm.DeepEPExchange.__new__(auto_ep_comm.DeepEPExchange)
        exchange.buffer = self.Buffer(self, log)
        exchange.deep_ep = SimpleNamespace(topk_idx_t=torch.int64)
        exchange.num_experts, exchange.num_sms, exchange.last_handle = self.EXPERTS, 12, None
        slot = ExpertWeightGradSlot()

        def fail_weight_gradients():
            log.append("weight_grads_failed")
            raise RuntimeError("weight gradients failed")

        slot.defer(fail_weight_gradients)
        inputs = self.inputs.clone().requires_grad_(True)
        weights = [weight.clone().requires_grad_(True) for weight in self.weights]
        received, _, _ = auto_ep_comm.deepep_dispatch(exchange,
                                                      inputs,
                                                      self.routing,
                                                      torch.ones(self.TOKENS, self.TOP_K),
                                                      weight_grad_slot=slot,
                                                      expert_weights=weights)
        previous = torch._C._get_sm_carveout_experimental()
        with self.assertRaisesRegex(RuntimeError, "weight gradients failed"):
            received.sum().backward()
        self.assertEqual(log[-3:], ["combine_async", "weight_grads_failed", "wait"])
        self.assertEqual(torch._C._get_sm_carveout_experimental(), previous)


class TestCheckpointRecomputeLayout(unittest.TestCase):
    """Activation-checkpoint recompute must reproduce the forward's dispatch layout.

    DeepEP's received row order depends on arrival timing. A non-reentrant
    checkpoint keeps the forward's autograd nodes, and with them the forward's
    handle, while replacing the activations they saved with recomputed ones.
    A recompute that dispatched afresh would give the experts rows in another
    order than combine's backward scatters gradients into.
    """

    TOKENS = 6
    TOP_K = 2
    EXPERTS = 3
    HIDDEN = 4

    class ArrivalOrderBuffer:
        """DeepEP's dispatch and combine contract, with a new arrival order for every fresh dispatch."""

        def __init__(self, num_experts):
            self.num_experts = num_experts
            self.fresh_dispatches = 0
            self.cached_dispatches = 0
            self.combines = 0

        def dispatch(self, tokens, *, topk_idx=None, topk_weights=None, handle=None, do_expand=False, **kwargs):
            if handle is None:
                assert do_expand
                self.fresh_dispatches += 1
                slots = []
                for expert in range(self.num_experts):
                    arrived = (topk_idx == expert).nonzero().tolist()
                    # Rotate each expert's arrivals by a different amount on every fresh dispatch.
                    shift = self.fresh_dispatches % max(len(arrived), 1)
                    slots += arrived[shift:] + arrived[:shift]
                token_of_row = torch.tensor([token for token, _ in slots])
                slot_of_row = torch.tensor([slot for _, slot in slots])
                counts = torch.bincount(topk_idx.flatten(), minlength=self.num_experts)
                handle = SimpleNamespace(do_expand=True,
                                         topk_idx=topk_idx.clone(),
                                         token_of_row=token_of_row,
                                         slot_of_row=slot_of_row,
                                         num_expanded_tokens=len(slots),
                                         psum_num_recv_tokens_per_expert=torch.cumsum(counts, 0))
            else:
                assert topk_idx is None and do_expand == handle.do_expand
                self.cached_dispatches += 1
            weights = None if topk_weights is None else topk_weights[handle.token_of_row, handle.slot_of_row]
            return tokens[handle.token_of_row], None, weights, handle, None

        def combine(self, rows, *, handle, topk_weights=None, **kwargs):
            self.combines += 1
            combined = rows.new_zeros(TestCheckpointRecomputeLayout.TOKENS,
                                      rows.shape[1]).index_add(0, handle.token_of_row, rows)
            combined_weights = None
            if topk_weights is not None:
                combined_weights = topk_weights.new_zeros(TestCheckpointRecomputeLayout.TOKENS,
                                                          TestCheckpointRecomputeLayout.TOP_K)
                combined_weights[handle.token_of_row, handle.slot_of_row] = topk_weights
            return combined, combined_weights, None

    def exchange(self):
        exchange = auto_ep_comm.DeepEPExchange.__new__(auto_ep_comm.DeepEPExchange)
        exchange.buffer = self.ArrivalOrderBuffer(self.EXPERTS)
        exchange.deep_ep = SimpleNamespace(topk_idx_t=torch.int64)
        exchange.num_experts = self.EXPERTS
        exchange.num_sms = 12
        exchange.last_handle = None
        return exchange

    def setUp(self):
        # Small integers keep every sum exact, so arrival order alone cannot change a result, while pairing a
        # gradient row with another token's activation still does.
        generator = torch.Generator().manual_seed(0)

        def integers(*shape):
            return torch.randint(-3, 4, shape, generator=generator).float()

        self.routing = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 0], [1, 0], [2, 1]])
        self.expert_weights = integers(self.EXPERTS, self.HIDDEN, self.HIDDEN)
        self.gate = integers(self.HIDDEN, self.TOP_K)
        self.inputs = integers(self.TOKENS, self.HIDDEN)
        self.target = integers(self.TOKENS, self.HIDDEN)

    def moe(self, exchange, replay, expert_weights, gate, x):
        """Dispatch, a per-expert matmul over each expert's contiguous rows, weighting, combine."""
        scores = x @ gate
        received, recv_weights, _ = auto_ep_comm.deepep_dispatch(exchange, x, self.routing, scores, replay=replay)
        handle = exchange.last_handle
        prefix = handle.psum_num_recv_tokens_per_expert.tolist()
        starts = [0] + prefix[:-1]
        outputs = [
            received[start:end] @ expert_weights[expert] for expert, (start, end) in enumerate(zip(starts, prefix))
        ]
        weighted = torch.cat(outputs) * recv_weights.unsqueeze(-1)
        return auto_ep_comm.deepep_combine(exchange, weighted, handle)

    def gradients(self, mode, micro_batches=1, replay=True):
        exchange = self.exchange()
        layer_replay = auto_ep_comm.DeepEPCheckpointReplay() if replay else None
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        gate = self.gate.clone().requires_grad_(True)
        input_grads = []
        for micro in range(micro_batches):
            x = (self.inputs + micro).requires_grad_(True)
            function = functools.partial(self.moe, exchange, layer_replay, expert_weights, gate)
            if mode == "off":
                output = function(x)
            else:
                output = torch.utils.checkpoint.checkpoint(function, x, use_reentrant=mode == "reentrant")
            (output * self.target).sum().backward()
            input_grads.append(x.grad)
        return {"experts": expert_weights.grad, "gate": gate.grad, "input": torch.stack(input_grads)}, exchange

    def assert_same(self, actual, expected):
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)

    def test_a_fresh_recompute_dispatch_corrupts_non_reentrant_gradients(self):
        # Documents the failure the replay exists to prevent, on this fake's arrival order.
        expected, _ = self.gradients("off")
        actual, _ = self.gradients("non_reentrant", replay=False)

        self.assertFalse(torch.equal(actual["experts"], expected["experts"]))

    def test_every_checkpoint_mode_matches_no_checkpoint_bitwise(self):
        expected, _ = self.gradients("off", micro_batches=3)
        for mode in ("non_reentrant", "reentrant"):
            with self.subTest(mode=mode):
                actual, _ = self.gradients(mode, micro_batches=3)
                self.assert_same(actual, expected)

    def test_nested_non_reentrant_checkpoint_matches_no_checkpoint(self):
        expected, _ = self.gradients("off", micro_batches=3)
        for trainable_inputs in (False, True):
            with self.subTest(trainable_inputs=trainable_inputs):
                exchange = self.exchange()
                replay = auto_ep_comm.DeepEPCheckpointReplay()
                expert_weights = self.expert_weights.clone().requires_grad_(True)
                gate = self.gate.clone().requires_grad_(trainable_inputs)
                input_grads = []

                def nested(x, weights, scores):
                    function = functools.partial(self.moe, exchange, replay, weights, scores)
                    return torch.utils.checkpoint.checkpoint(function, x, use_reentrant=False)

                for micro in range(3):
                    x = (self.inputs + micro).requires_grad_(trainable_inputs)
                    # Passing the trainable weights explicitly also permits a reentrant outer checkpoint when
                    # tokens and the gate are frozen.
                    output = torch.utils.checkpoint.checkpoint(nested, x, expert_weights, gate, use_reentrant=True)
                    (output * self.target).sum().backward()
                    if trainable_inputs:
                        input_grads.append(x.grad)
                torch.testing.assert_close(expert_weights.grad, expected["experts"], rtol=0, atol=0)
                if trainable_inputs:
                    torch.testing.assert_close(gate.grad, expected["gate"], rtol=0, atol=0)
                    torch.testing.assert_close(torch.stack(input_grads), expected["input"], rtol=0, atol=0)

    def test_non_reentrant_recompute_reuses_the_handle_and_stops_before_combine(self):
        _, exchange = self.gradients("non_reentrant", micro_batches=2)

        # One fresh forward dispatch per micro-batch, its recompute replayed on the cached handle, and one
        # cached dispatch for combine's backward. Early stop skips the recomputed combine.
        self.assertEqual(exchange.buffer.fresh_dispatches, 2)
        self.assertEqual(exchange.buffer.cached_dispatches, 4)
        self.assertEqual(exchange.buffer.combines, 4)

    def test_reentrant_recompute_dispatches_afresh(self):
        # Its forward builds no graph, so there is nothing to match and the rebuilt graph is self-consistent.
        _, exchange = self.gradients("reentrant")

        self.assertEqual(exchange.buffer.fresh_dispatches, 2)
        self.assertEqual(exchange.buffer.combines, 3)

    def test_retain_graph_backward_twice_replays_again(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        output = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)
        loss = (output * self.target).sum()
        loss.backward(retain_graph=True)
        first = expert_weights.grad.clone()
        expert_weights.grad = None
        loss.backward()

        torch.testing.assert_close(expert_weights.grad, first, rtol=0, atol=0)

    def test_two_pending_forwards_fail_rather_than_guess(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        outputs = [torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False) for _ in range(2)]

        with self.assertRaisesRegex(RuntimeError, "use_reentrant=True"):
            sum((output * self.target).sum() for output in outputs).backward()

    def test_a_retained_graph_interleaved_with_a_new_forward_is_rejected(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        retained = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)
        loss = (retained * self.target).sum()
        loss.backward(retain_graph=True)
        newer = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)

        # Identical routing cannot tell the two live graphs' arrival layouts apart. A second backward of the
        # older graph must not silently choose the newer graph's handle.
        with self.assertRaisesRegex(RuntimeError, "autograd graphs are still alive"):
            loss.backward()
        self.assertTrue(newer.requires_grad)

    def test_a_discarded_forward_does_not_block_the_next_recompute(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        # A forward whose graph is dropped without a backward, such as a logged validation loss.
        torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False).sum().item()
        output = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)
        (output * self.target).sum().backward()

        expected, _ = self.gradients("off")
        torch.testing.assert_close(expert_weights.grad, expected["experts"], rtol=0, atol=0)

    def test_a_no_grad_forward_does_not_block_checkpoint_backward(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        gate = self.gate.clone().requires_grad_(True)
        inputs = self.inputs.clone().requires_grad_(True)
        with torch.no_grad():
            no_grad_output = self.moe(exchange, replay, expert_weights, gate, inputs)
        function = functools.partial(self.moe, exchange, replay, expert_weights, gate)
        output = torch.utils.checkpoint.checkpoint(function, inputs, use_reentrant=False)
        (output * self.target).sum().backward()

        expected, _ = self.gradients("off")
        self.assert_same({
            "experts": expert_weights.grad,
            "gate": gate.grad,
            "input": inputs.grad.unsqueeze(0)
        }, expected)
        self.assertFalse(no_grad_output.requires_grad)

    def test_discarded_plain_forward_does_not_block_checkpoint_with_gc_disabled(self):
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        # Only the experts are trainable, so the dispatch itself builds no autograd node.
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            discarded = function(self.inputs)
            del discarded
            output = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)
            (output * self.target).sum().backward()
        finally:
            if gc_was_enabled:
                gc.enable()
        expected, _ = self.gradients("off")
        torch.testing.assert_close(expert_weights.grad, expected["experts"], rtol=0, atol=0)

    def test_frozen_inputs_with_trainable_experts_still_replay_the_layout(self):
        expected, _ = self.gradients("off")
        exchange = self.exchange()
        replay = auto_ep_comm.DeepEPCheckpointReplay()
        expert_weights = self.expert_weights.clone().requires_grad_(True)
        function = functools.partial(self.moe, exchange, replay, expert_weights, self.gate)
        output = torch.utils.checkpoint.checkpoint(function, self.inputs, use_reentrant=False)
        (output * self.target).sum().backward()

        torch.testing.assert_close(expert_weights.grad, expected["experts"], rtol=0, atol=0)

    def test_a_recompute_with_different_routing_is_rejected(self):
        exchange = self.exchange()
        handle = exchange.dispatch(self.inputs, self.routing, torch.ones(self.TOKENS, self.TOP_K))[2]

        with self.assertRaisesRegex(RuntimeError, "different routing"):
            exchange.replay_dispatch(self.inputs, self.routing.flip(-1), torch.ones(self.TOKENS, self.TOP_K), handle)
        with self.assertRaisesRegex(RuntimeError, "routing of shape"):
            exchange.replay_dispatch(self.inputs, self.routing[:, :1], torch.ones(self.TOKENS, 1), handle)


class TestAutogradSignatures(unittest.TestCase):
    """Both directions must return a gradient for every differentiable input.

    A missing router-weight gradient does not fail loudly: training runs, the
    loss falls, and the gate simply never learns. These check the arity that
    carries it rather than leaving it to a live run to reveal.
    """

    @staticmethod
    def gradient_count(function) -> int:
        """How many values the backward returns, parsed rather than counted.

        Counting commas in the source would also count the ones inside calls
        like ``_conform_rows(grad, shape)``.
        """
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return)]
        assert returns, "backward has no return statement"
        value = returns[-1].value
        return len(value.elts) if isinstance(value, ast.Tuple) else 1

    def test_dispatch_backward_returns_a_gradient_per_input(self):
        # ctx is not an input autograd returns a gradient for.
        inputs = len(inspect.signature(_DeepEPDispatch.forward).parameters) - 1

        # The expert weights arrive as varargs when the backward overlaps, and return through *expert_grads.
        self.assertEqual(inputs, 7)
        self.assertEqual(self.gradient_count(_DeepEPDispatch.backward), inputs)

    def test_combine_backward_returns_a_gradient_per_input(self):
        # Combine takes no weights: DeepEP would not apply them, so the layer
        # folds them into the rows before calling it.
        inputs = len(inspect.signature(_DeepEPCombine.forward).parameters) - 1

        self.assertEqual(inputs, 3)
        self.assertEqual(self.gradient_count(_DeepEPCombine.backward), inputs)

    def test_dispatch_forward_returns_weights_so_they_stay_differentiable(self):
        # The received weights have to leave the custom function as an output;
        # reading them off the exchange afterwards puts them outside the graph.
        source = inspect.getsource(_DeepEPDispatch.forward)

        self.assertIn("return received, recv_weights", source)


class TestSkipRecomputeCombine(unittest.TestCase):
    """skip_recompute_combine: the decoder layer's reentrant recompute records the combine without running it."""

    TOKENS, TOP_K, EXPERTS, HIDDEN, INTER = 24, 2, 4, 16, 8

    class Buffer:
        """DeepEP's expanded dispatch/combine contract on one rank, logging which calls ran."""

        def __init__(self, test, log):
            self.test = test
            self.log = log

        def dispatch(self, tokens, *, topk_idx=None, topk_weights=None, handle=None, do_expand=False, **kwargs):
            test = self.test
            if handle is None:
                self.log.append("dispatch")
                slots = [(t, k) for e in range(test.EXPERTS) for t, k in (topk_idx == e).nonzero().tolist()]
                counts = torch.bincount(topk_idx.flatten(), minlength=test.EXPERTS)
                handle = SimpleNamespace(do_expand=do_expand,
                                         topk_idx=topk_idx.clone(),
                                         token_of_row=torch.tensor([t for t, _ in slots], dtype=torch.long),
                                         slot_of_row=torch.tensor([k for _, k in slots], dtype=torch.long),
                                         num_expanded_tokens=len(slots),
                                         psum_num_recv_tokens_per_expert=torch.cumsum(counts, 0))
            else:
                self.log.append("cached_dispatch")
            weights = None if topk_weights is None else topk_weights[handle.token_of_row, handle.slot_of_row]
            # A real buffer hands back more rows than arrived.
            rows = torch.cat([tokens[handle.token_of_row], tokens.new_full((3, tokens.shape[1]), float("nan"))])
            return rows, None, weights, handle, None

        def combine(self, rows, *, handle, topk_weights=None, **kwargs):
            self.log.append("combine")
            rows = rows[:handle.num_expanded_tokens]
            num_tokens = handle.topk_idx.shape[0]
            combined = rows.new_zeros(num_tokens, rows.shape[1]).index_add(0, handle.token_of_row, rows)
            combined_weights = None
            if topk_weights is not None:
                combined_weights = topk_weights.new_zeros(num_tokens, self.test.TOP_K)
                combined_weights[handle.token_of_row, handle.slot_of_row] = topk_weights[:handle.num_expanded_tokens]
            return combined, combined_weights, None

    class DecoderLayer(torch.nn.Module):
        """A Hugging Face decoder layer as far as the contract goes: its own checkpoint, and a residual add."""

        def __init__(self, mlp, gate, routing, checkpoint_func, reads_output=False):
            super().__init__()
            self.mlp = mlp
            self.gate = torch.nn.Parameter(gate.clone())
            self.routing = routing
            self.gradient_checkpointing = checkpoint_func is not None
            self._gradient_checkpointing_func = checkpoint_func
            self.reads_output = reads_output

        def block(self, x):
            scores = torch.softmax(x.float() @ self.gate.float(), dim=-1).gather(1, self.routing)
            counts = torch.bincount(self.routing.flatten(), minlength=self.gate.shape[1])
            router_output = auto_ep_layer.RouterOutput(top_scores=scores,
                                                       selected_experts=self.routing,
                                                       num_tokens_per_expert=counts)
            moe = self.mlp._deepep_route(x, router_output)
            if self.reads_output:
                # Outside the contract: the product saves the MoE output for its backward.
                return x + moe * moe
            return x + moe

        def forward(self, x):
            if self.gradient_checkpointing and self.training:
                return self._gradient_checkpointing_func(self.block, x)
            return self.block(x)

    def setUp(self):
        torch.manual_seed(0)
        self.routing = torch.randint(0, self.EXPERTS, (self.TOKENS, self.TOP_K))
        self.inputs = torch.randn(self.TOKENS, self.HIDDEN).bfloat16()
        self.gate = torch.randn(self.HIDDEN, self.EXPERTS).bfloat16()
        self.expert_weights = [
            torch.randn(self.EXPERTS, self.INTER, self.HIDDEN) * 0.3,
            torch.randn(self.EXPERTS, self.HIDDEN, self.INTER) * 0.3,
            torch.randn(self.EXPERTS, self.INTER, self.HIDDEN) * 0.3,
        ]
        self.target = torch.randn(self.TOKENS, self.HIDDEN)

    def make_layer(self, log, skip, score_apply, use_grouped_mm=True):
        from deepspeed.moe.ep_experts import GroupedExperts

        exchange = auto_ep_comm.DeepEPExchange.__new__(auto_ep_comm.DeepEPExchange)
        exchange.buffer = self.Buffer(self, log)
        exchange.deep_ep = SimpleNamespace(topk_idx_t=torch.int64)
        exchange.num_experts, exchange.num_sms, exchange.last_handle = self.EXPERTS, 12, None
        exchange.num_max_tokens_per_rank = self.TOKENS
        # A form without a Triton kernel, so the CPU route runs wherever Triton is installed.
        experts = GroupedExperts(dim=self.HIDDEN,
                                 hidden_dim=self.INTER,
                                 num_experts=self.EXPERTS,
                                 use_grouped_mm=use_grouped_mm,
                                 disable_triton_grouped_mm=True,
                                 activation="geglu_tanh").bfloat16()
        with torch.no_grad():
            for name, value in zip(("w1", "w2", "w3"), self.expert_weights):
                getattr(experts, name).copy_(value)
        # Only the attributes the DeepEP route reads, without building a router or a buffer.
        layer = auto_ep_layer.AutoEPMoELayer.__new__(auto_ep_layer.AutoEPMoELayer)
        torch.nn.Module.__init__(layer)
        layer.experts = experts
        layer._deepep_exchange = exchange
        layer._deepep_replay = auto_ep_comm.DeepEPCheckpointReplay()
        layer.num_local_experts = self.EXPERTS
        layer.score_apply = score_apply
        layer.row_weighting_impl = "eager"
        layer.skip_recompute_combine = skip
        layer.overlap_weight_grad = False
        layer.dw_staging = None
        layer._decoder_layer = None
        return layer

    def run_block(self,
                  skip,
                  checkpoint_func,
                  score_apply="post",
                  reads_output=False,
                  attach=True,
                  routing=None,
                  steps=1,
                  training=True,
                  outer_reentrant=False,
                  row_weighting_impl="eager",
                  use_grouped_mm=True):
        log = []
        layer = self.make_layer(log, skip, score_apply, use_grouped_mm)
        layer.row_weighting_impl = row_weighting_impl
        decoder = self.DecoderLayer(layer, self.gate, self.routing if routing is None else routing, checkpoint_func,
                                    reads_output)
        decoder.train(training)
        if attach:
            layer.attach_decoder_layer(decoder)

        def outer_block(inputs):
            hidden = decoder(inputs)
            return hidden * hidden

        initial_routing = decoder.routing
        step_results = []
        for step in range(steps):
            decoder.zero_grad(set_to_none=True)
            decoder.routing = (initial_routing + step) % self.EXPERTS
            x = (self.inputs + step).requires_grad_(True)
            output = checkpoint(outer_block, x, use_reentrant=True) if outer_reentrant else decoder(x)
            (output.float() * self.target).sum().backward()
            result = {"output": output.detach(), "x": x.grad, "gate": decoder.gate.grad}
            result.update({name: getattr(layer.experts, name).grad for name in ("w1", "w2", "w3")})
            step_results.append(result)
        result = {}
        for name in step_results[0]:
            values = [step[name] for step in step_results]
            result[name] = values[0] if steps == 1 else torch.stack(values)
        return result, log

    @staticmethod
    def reentrant():
        return functools.partial(checkpoint, use_reentrant=True)

    def test_recorded_recompute_matches_the_normal_recompute_bitwise(self):
        routings = {"spread": self.routing, "empty_expert": self.routing % (self.EXPERTS - 1)}
        for (routing_name, routing), score_apply in itertools.product(routings.items(), ("post", "pre")):
            with self.subTest(routing=routing_name, score_apply=score_apply):
                normal, normal_log = self.run_block(False, self.reentrant(), score_apply, routing=routing)
                skipped, skipped_log = self.run_block(True, self.reentrant(), score_apply, routing=routing)
                for name, expected in normal.items():
                    self.assertTrue(torch.equal(skipped[name], expected), name)
                # Forward, recompute, then backward's cached dispatch and the dispatch's combine. The recompute
                # still dispatches, since backward needs the experts' activations, but does not combine.
                self.assertEqual(normal_log,
                                 ["dispatch", "combine", "dispatch", "combine", "cached_dispatch", "combine"])
                self.assertEqual(skipped_log, ["dispatch", "combine", "dispatch", "cached_dispatch", "combine"])

    def test_nothing_is_skipped_without_a_recompute(self):
        for training in (True, False):
            with self.subTest(training=training):
                normal, normal_log = self.run_block(False, None, training=training)
                skipped, skipped_log = self.run_block(True, None, training=training)
                for name, expected in normal.items():
                    self.assertTrue(torch.equal(skipped[name], expected), name)
                self.assertEqual(skipped_log, normal_log)
                self.assertEqual(skipped_log, ["dispatch", "combine", "cached_dispatch", "combine"])

    def test_outer_recompute_respects_the_decoder_training_state(self):
        for training, score_apply in itertools.product((True, False), ("pre", "post")):
            with self.subTest(training=training, score_apply=score_apply):
                kwargs = dict(score_apply=score_apply, training=training, outer_reentrant=True)
                normal, normal_log = self.run_block(False, self.reentrant(), **kwargs)
                for name, expected in normal.items():
                    self.assertTrue(torch.isfinite(expected).all(), name)
                if not training:
                    with self.assertRaisesRegex(RuntimeError, "skip_recompute_combine.*training mode"):
                        self.run_block(True, self.reentrant(), **kwargs)
                    continue
                skipped, skipped_log = self.run_block(True, self.reentrant(), **kwargs)
                for name, expected in normal.items():
                    self.assertTrue(torch.equal(skipped[name], expected), name)
                self.assertEqual(skipped_log.count("combine"), normal_log.count("combine") - 1)

    def test_repeated_steps_do_not_replay_the_previous_steps_dispatch(self):
        for score_apply in ("pre", "post"):
            normal, normal_log = self.run_block(False, self.reentrant(), score_apply, steps=3)
            skipped, skipped_log = self.run_block(True, self.reentrant(), score_apply, steps=3)
            for name, expected in normal.items():
                self.assertTrue(torch.equal(skipped[name], expected), name)
            self.assertEqual(normal_log,
                             ["dispatch", "combine", "dispatch", "combine", "cached_dispatch", "combine"] * 3)
            self.assertEqual(skipped_log, ["dispatch", "combine", "dispatch", "cached_dispatch", "combine"] * 3)

    def test_activation_weighting_is_not_applied_twice_when_the_combine_is_skipped(self):
        for routing in (self.routing, self.routing % (self.EXPERTS - 1)):
            # Sequential experts, so this also runs on builds without torch._grouped_mm.
            kwargs = dict(row_weighting_impl="activation", routing=routing, steps=2, use_grouped_mm=False)
            normal, normal_log = self.run_block(False, self.reentrant(), **kwargs)
            skipped, skipped_log = self.run_block(True, self.reentrant(), **kwargs)
            for name, expected in normal.items():
                torch.testing.assert_close(skipped[name], expected, rtol=0, atol=0, msg=name)
            self.assertEqual(skipped_log.count("combine"), normal_log.count("combine") - 2)

    def test_the_skipped_combine_returns_nan_so_a_reader_fails_loudly(self):
        normal, _ = self.run_block(False, self.reentrant(), reads_output=True)
        skipped, _ = self.run_block(True, self.reentrant(), reads_output=True)
        self.assertTrue(torch.isfinite(normal["x"]).all())
        self.assertTrue(torch.isnan(skipped["x"]).any())

        log = []
        layer = self.make_layer(log, True, "post")
        handle = SimpleNamespace(topk_idx=self.routing)
        recorded = auto_ep_comm.deepep_record_combine(layer._deepep_exchange, torch.ones(5, self.HIDDEN), handle)
        self.assertEqual(recorded.shape, (self.TOKENS, self.HIDDEN))
        self.assertTrue(torch.isnan(recorded).all())
        self.assertEqual(log, [])

    def test_any_other_recompute_is_rejected(self):
        non_reentrant = functools.partial(checkpoint, use_reentrant=False)
        another_function = lambda function, *args: checkpoint(function, *args, use_reentrant=True)
        cases = {
            "not attached to a decoder layer": dict(checkpoint_func=self.reentrant(), attach=False),
            "non-reentrant checkpointing": dict(checkpoint_func=non_reentrant),
            "a checkpoint function other than torch's": dict(checkpoint_func=another_function),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(RuntimeError, "skip_recompute_combine"):
                self.run_block(True, **kwargs)

        # A checkpoint that spans the decoder layer from outside, with its own checkpointing off.
        layer = self.make_layer([], True, "post")
        decoder = self.DecoderLayer(layer, self.gate, self.routing, None)
        layer.attach_decoder_layer(decoder)
        x = self.inputs.clone().requires_grad_(True)
        output = checkpoint(decoder, x, use_reentrant=True)
        with self.assertRaisesRegex(RuntimeError, "skip_recompute_combine"):
            output.float().sum().backward()

    def test_recorded_eager_row_weighting_backward_matches_autograd_bitwise(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                rows = torch.randn(32, self.HIDDEN).to(dtype)
                weights = torch.rand(32, 1)
                grad_output = torch.randn(32, self.HIDDEN).to(dtype)
                gradients = []
                for apply in (auto_ep_layer.apply_deepep_row_weights, auto_ep_layer.record_deepep_row_weights):
                    leaf_rows = rows.clone().requires_grad_(True)
                    leaf_weights = weights.clone().requires_grad_(True)
                    output = apply(leaf_rows, leaf_weights, "eager")
                    self.assertEqual((output.shape, output.dtype), (rows.shape, dtype))
                    output.backward(grad_output)
                    gradients.append((leaf_rows.grad, leaf_weights.grad))
                (rows_eager, weights_eager), (rows_recorded, weights_recorded) = gradients
                self.assertTrue(torch.equal(rows_recorded, rows_eager))
                self.assertTrue(torch.equal(weights_recorded, weights_eager))


@pytest.mark.skipif(os.environ.get("DS_ACCELERATOR") == "cpu", reason="fused row weighting needs CUDA and Triton")
class TestRecordedFusedRowWeightingCUDA(DistributedTest):
    world_size = 1
    init_distributed = False

    def test_recorded_fused_row_weighting_backward_matches_the_fused_one_bitwise(self):
        from deepspeed.ops.triton_ops import autoep_fused_token_ops as fused_token_ops

        if not (get_accelerator().device_name() == "cuda" and fused_token_ops.is_available()):
            pytest.skip("the fused row weighting needs CUDA and Triton")
        device = get_accelerator().current_device_name()
        generator = torch.Generator(device=device).manual_seed(8745)
        rows = torch.randn(64, 256, device=device, generator=generator).bfloat16()
        weights = torch.rand(64, 1, device=device, generator=generator)
        grad_output = torch.randn(rows.shape, device=device, dtype=rows.dtype, generator=generator)
        gradients = []
        for apply in (auto_ep_layer.apply_deepep_row_weights, auto_ep_layer.record_deepep_row_weights):
            leaf_rows = rows.clone().requires_grad_(True)
            leaf_weights = weights.clone().requires_grad_(True)
            apply(leaf_rows, leaf_weights, "fused").backward(grad_output)
            gradients.append((leaf_rows.grad, leaf_weights.grad))
        (rows_fused, weights_fused), (rows_recorded, weights_recorded) = gradients
        assert torch.equal(rows_recorded, rows_fused)
        assert torch.equal(weights_recorded, weights_fused)


if __name__ == "__main__":
    unittest.main()
