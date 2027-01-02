# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Conformance tests for the RolloutEngine interface.

Validates the dataclass invariants and exercises the interface against a
``FakeRollout`` so the contract is testable without GPUs or a model. The real
backends are tested manually with a launched training script (see README).
"""

import pytest
import torch

import deepspeed.runtime.rollout as rollout_module
from deepspeed.runtime.rollout import (
    JSDLossOutput,
    RolloutBatch,
    RolloutEngine,
    RolloutRequest,
    ResponseTokenBatch,
    SamplingConfig,
    build_rollout,
    generalized_jsd_loss,
)

# --- dataclass invariants ---------------------------------------------------


def test_rollout_request_validates_shapes():
    with pytest.raises(ValueError, match="must be 2-D"):
        RolloutRequest(prompt_ids=torch.zeros(8), prompt_attention_mask=torch.ones(8))
    with pytest.raises(ValueError, match="does not match"):
        RolloutRequest(prompt_ids=torch.zeros(2, 4, dtype=torch.long), prompt_attention_mask=torch.ones(2, 5))


def test_rollout_batch_validates_shapes():
    with pytest.raises(ValueError, match="must be 2-D"):
        RolloutBatch(input_ids=torch.zeros(8, dtype=torch.long),
                     attention_mask=torch.ones(8),
                     response_start_idx=torch.tensor([4]))
    with pytest.raises(ValueError, match="does not match"):
        RolloutBatch(input_ids=torch.zeros(2, 4, dtype=torch.long),
                     attention_mask=torch.ones(2, 5),
                     response_start_idx=torch.tensor([4, 4]))
    with pytest.raises(ValueError, match="1-D of length"):
        RolloutBatch(input_ids=torch.zeros(2, 4, dtype=torch.long),
                     attention_mask=torch.ones(2, 4),
                     response_start_idx=torch.tensor([4]))


def test_rollout_batch_accessors():
    batch = RolloutBatch(
        input_ids=torch.zeros(3, 12, dtype=torch.long),
        attention_mask=torch.ones(3, 12),
        response_start_idx=torch.tensor([4, 5, 6]),
    )
    assert batch.batch_size == 3
    assert batch.seq_len == 12


def test_sampling_config_defaults():
    cfg = SamplingConfig(max_new_tokens=32)
    assert cfg.temperature == 1.0
    assert cfg.top_p == 1.0
    assert cfg.top_k == -1
    assert cfg.n_samples_per_prompt == 1
    assert cfg.continuous_batch_size is None


def test_continuous_batching_details_are_not_public_exports():
    assert "ContinuousBatchRequest" not in rollout_module.__all__
    assert "ContinuousBatchScheduler" not in rollout_module.__all__
    assert "ContinuousBatchUpdate" not in rollout_module.__all__


def test_response_token_batch_masks_prompts_and_padding():
    rollout = RolloutBatch(
        input_ids=torch.tensor([[0, 11, 12, 21, 2, 0], [13, 14, 15, 22, 23, 2]]),
        attention_mask=torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]),
        response_start_idx=torch.tensor([3, 3]),
    )

    response_batch = ResponseTokenBatch.from_rollout(rollout)

    assert torch.equal(response_batch.input_ids, rollout.input_ids)
    assert response_batch.target_ids.tolist() == [[11, 12, 21, 2, 0], [14, 15, 22, 23, 2]]
    assert response_batch.response_mask.tolist() == [[False, False, True, True, False],
                                                     [False, False, True, True, True]]


@pytest.mark.parametrize("response_start_idx", [torch.tensor([0]), torch.tensor([4]), torch.tensor([2.0])])
def test_response_token_batch_rejects_invalid_response_boundaries(response_start_idx):
    rollout = RolloutBatch(
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        response_start_idx=response_start_idx,
    )

    with pytest.raises(ValueError):
        ResponseTokenBatch.from_rollout(rollout)


def test_response_token_batch_aligns_causal_logits():
    rollout = RolloutBatch(
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        response_start_idx=torch.tensor([2]),
    )
    logits = torch.randn(1, 3, 5)

    response_batch = ResponseTokenBatch.from_rollout(rollout)

    assert torch.equal(response_batch.select_causal_logits(logits), logits[:, :-1])
    with pytest.raises(ValueError, match="sequence"):
        response_batch.select_causal_logits(torch.randn(1, 2, 5))


@pytest.mark.parametrize(
    "beta, expected",
    [
        (
            0.0,
            0.5 * torch.log(torch.tensor(0.5 / 0.8)) + 0.5 * torch.log(torch.tensor(0.5 / 0.2)),
        ),
        (
            1.0,
            0.8 * torch.log(torch.tensor(0.8 / 0.5)) + 0.2 * torch.log(torch.tensor(0.2 / 0.5)),
        ),
        (
            0.5,
            0.5 * (0.5 * torch.log(torch.tensor(0.5 / 0.65)) + 0.5 * torch.log(torch.tensor(0.5 / 0.35))) + 0.5 *
            (0.8 * torch.log(torch.tensor(0.8 / 0.65)) + 0.2 * torch.log(torch.tensor(0.2 / 0.35))),
        ),
    ],
)
def test_generalized_jsd_loss_covers_beta_variants(beta, expected):
    student_logits = torch.log(torch.tensor([[[0.8, 0.2], [0.5, 0.5]]]))
    teacher_logits = torch.log(torch.tensor([[[0.5, 0.5], [0.9, 0.1]]]))
    response_mask = torch.tensor([[True, False]])

    output = generalized_jsd_loss(student_logits, teacher_logits, response_mask, beta=beta)

    assert isinstance(output, JSDLossOutput)
    assert output.valid_token_count.item() == 1
    assert torch.allclose(output.loss_sum, expected)
    assert torch.allclose(output.loss, expected)


def test_generalized_jsd_loss_supports_top_k_and_empty_response_masks():
    student_logits = torch.tensor([[[20.0, 0.0, 0.0]]])
    teacher_logits = torch.tensor([[[0.0, 10.0, 9.0]]])
    response_mask = torch.tensor([[True]])

    top_one = generalized_jsd_loss(student_logits, teacher_logits, response_mask, teacher_top_k=1)
    empty = generalized_jsd_loss(student_logits, teacher_logits, torch.tensor([[False]]))

    assert top_one.loss.item() == pytest.approx(0.0)
    assert empty.valid_token_count.item() == 0
    assert empty.loss.item() == pytest.approx(0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_generalized_jsd_loss_counts_tokens_exactly_for_low_precision_logits(dtype):
    # 97992 valid tokens: not representable in bf16, and past fp16's largest finite value of 65504.
    torch.manual_seed(0)
    student_logits = torch.randn(24, 4096, 4).to(dtype)
    teacher_logits = torch.randn(24, 4096, 4).to(dtype)
    response_mask = torch.ones(24, 4096, dtype=torch.bool)
    response_mask[:, :13] = False

    output = generalized_jsd_loss(student_logits, teacher_logits, response_mask)
    reference = generalized_jsd_loss(student_logits.float(), teacher_logits.float(), response_mask)

    assert output.valid_token_count.item() == response_mask.sum().item()
    assert output.loss.item() == pytest.approx(reference.loss.item(), rel=5e-2)


# --- interface conformance via FakeRollout ---------------------------------


class FakeRollout(RolloutEngine):
    """Deterministic stub: appends ``[42] * max_new_tokens`` to each prompt."""

    name = "fake"

    def __init__(self, response_token: int = 42):
        self.response_token = response_token
        self.sync_calls: list = []

    def generate(self, request: RolloutRequest, sampling: SamplingConfig) -> RolloutBatch:
        B, T_p = request.prompt_ids.shape
        n = sampling.n_samples_per_prompt
        T_r = sampling.max_new_tokens

        prompts_expanded = request.prompt_ids.repeat_interleave(n, dim=0)
        attn_p_expanded = request.prompt_attention_mask.repeat_interleave(n, dim=0)
        response = torch.full((B * n, T_r), self.response_token, dtype=request.prompt_ids.dtype)
        response_attn = torch.ones((B * n, T_r), dtype=attn_p_expanded.dtype)

        input_ids = torch.cat([prompts_expanded, response], dim=1)
        attention_mask = torch.cat([attn_p_expanded, response_attn], dim=1)
        response_start_idx = torch.full((B * n, ), T_p, dtype=torch.long)
        return RolloutBatch(input_ids=input_ids, attention_mask=attention_mask, response_start_idx=response_start_idx)

    def sync_weights(self, step: int) -> None:
        self.sync_calls.append(step)


def test_fake_rollout_shape_basic():
    fake = FakeRollout()
    req = RolloutRequest(prompt_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
                         prompt_attention_mask=torch.ones(2, 3, dtype=torch.long))
    out = fake.generate(req, SamplingConfig(max_new_tokens=4))
    assert out.input_ids.shape == (2, 7)
    assert out.attention_mask.shape == (2, 7)
    # With left-padded (fully real here) prompts of width 3, response begins
    # at column 3 for every sample.
    assert out.response_start_idx.tolist() == [3, 3]


def test_fake_rollout_with_n_samples():
    fake = FakeRollout()
    req = RolloutRequest(prompt_ids=torch.tensor([[1, 2], [3, 4]]),
                         prompt_attention_mask=torch.ones(2, 2, dtype=torch.long))
    out = fake.generate(req, SamplingConfig(max_new_tokens=3, n_samples_per_prompt=4))
    assert out.input_ids.shape == (8, 5)
    assert out.response_start_idx.tolist() == [2] * 8


def test_fake_rollout_left_padded_prompts():
    fake = FakeRollout()
    # left-padded prompts: prompt B has only the last 2 positions real, but
    # response_start_idx still equals the prompt column width T_p.
    prompt_ids = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]])
    attn = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.long)
    req = RolloutRequest(prompt_ids=prompt_ids, prompt_attention_mask=attn)
    out = fake.generate(req, SamplingConfig(max_new_tokens=2))
    assert out.response_start_idx.tolist() == [4, 4]


def test_sync_records_steps():
    fake = FakeRollout()
    fake.sync_weights(0)
    fake.sync_weights(5)
    assert fake.sync_calls == [0, 5]


def test_engine_factory_unknown_raises():
    from deepspeed.runtime.rollout.base import RolloutConfig

    with pytest.raises(ValueError, match="Unknown rollout engine"):
        build_rollout(RolloutConfig(engine="totally_made_up"))


def test_engine_factory_hybrid_requires_generation_engine():
    from deepspeed.runtime.rollout.base import RolloutConfig

    with pytest.raises(ValueError, match="needs both"):
        build_rollout(RolloutConfig(engine="hybrid_engine"))


def test_engine_factory_builds_from_a_hybrid_engine_rollout_config():
    from types import SimpleNamespace
    from deepspeed.runtime.rollout import HybridEngineRollout, HybridEngineRolloutConfig

    engine = SimpleNamespace(module=torch.nn.Linear(1, 1))
    rollout = build_rollout(HybridEngineRolloutConfig(use_graph_capture=True),
                            generation_engine=engine,
                            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=None))
    assert isinstance(rollout, HybridEngineRollout)
    assert rollout.engine is engine
    assert rollout.use_graph_capture is True


def test_engine_factory_accepts_the_deprecated_student_engine_keyword():
    from types import SimpleNamespace
    from deepspeed.runtime.rollout import HybridEngineRolloutConfig

    engine = SimpleNamespace(module=torch.nn.Linear(1, 1))
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
    with pytest.warns(DeprecationWarning, match="student_engine"):
        rollout = build_rollout(HybridEngineRolloutConfig(), student_engine=engine, tokenizer=tokenizer)
    assert rollout.engine is engine
    with pytest.raises(TypeError, match="both generation_engine"):
        build_rollout(HybridEngineRolloutConfig(),
                      generation_engine=engine,
                      student_engine=engine,
                      tokenizer=tokenizer)
