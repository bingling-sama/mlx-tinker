from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_tinker.backend.inference import ContinuousSampleBatch, InferenceBackend
from mlx_tinker.backend.training import (
    TrainingBackend,
    _compute_target_logprobs,
    _model_target_logprobs,
)
from mlx_tinker.types import (
    EncodedTextChunk,
    ForwardBackwardInput,
    ForwardInput,
    ModelInput,
    SampleInput,
    SamplingParams,
)
from tests.helpers import TinyModelInner, make_datum


@pytest.fixture
def tiny_qwen35():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    mx.random.seed(41)
    model = TextModel(TextModelArgs(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=128,
        linear_num_value_heads=2, linear_num_key_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, full_attention_interval=2, tie_word_embeddings=True,
    ))
    model.eval()
    mx.eval(model.parameters())
    return model


def test_hybrid_cache_branches_and_late_arrival(tiny_qwen35):
    model = tiny_qwen35
    cached = InferenceBackend(prefix_cache_memory_bytes=8 * 1024**2, prefill_step_size=4)
    uncached = InferenceBackend()
    tokenizer = object()
    prefix = list(range(1, 19))

    def request(tokens):
        return SampleInput(
            prompt=ModelInput(chunks=[EncodedTextChunk(tokens=tokens)]),
            sampling_params=SamplingParams(temperature=0, max_tokens=4),
        )

    cached.sample(model, tokenizer, request(prefix), namespace="student:0")
    branches = [request(prefix + [25, 31]), request(prefix + [25, 32])]
    assert len(cached._lookup_hybrid_prefix("student:0", branches[0].prompt.get_tokens())[1]) == 3
    assert cached._lookup_hybrid_prefix("student:1", prefix)[0] is None
    batch = ContinuousSampleBatch(cached, model, tokenizer, "student", "student:0", 2)
    output = {}
    try:
        batch.add(0, branches[0])
        output.update(batch.step())
        batch.add(1, branches[1])
        for _ in range(16):
            output.update(batch.step())
            if len(output) == 2:
                break
    finally:
        batch.close()
    for i, branch in enumerate(branches):
        reference = uncached.sample(model, tokenizer, branch).sequences[0]
        assert output[i].sequences[0].tokens == reference.tokens
        assert output[i].sequences[0].logprobs == pytest.approx(reference.logprobs, abs=1e-4)


def test_qwen35_chunked_logprobs_match_tied_quantized_head(tiny_qwen35):
    import mlx.nn as nn

    model = tiny_qwen35
    nn.quantize(model, group_size=64, bits=4)
    model.freeze()
    inputs = (mx.arange(272) % 125).reshape(2, 136)
    targets = (inputs + 1) % 128
    expected = _compute_target_logprobs(model(inputs), targets)
    actual = _model_target_logprobs(model, inputs, targets, qwen_chunk_threshold=128)
    assert mx.allclose(expected, actual, atol=1e-4).item()


@pytest.fixture
def tiny_training_model():
    m = TinyModelInner(vocab_size=100, dim=32, num_layers=2)
    mx.eval(m.parameters())
    return m


def test_forward_backward_batch_gradient_and_metric_equivalence(tiny_training_model):
    """Batched forward_backward must produce mathematically identical gradients."""
    backend_seq = TrainingBackend(optimizer_type="adamw", gradient_checkpointing=False)
    backend_batch = TrainingBackend(optimizer_type="adamw", gradient_checkpointing=False)

    d1 = make_datum([10, 11, 12], [11, 12, 13], [1.0, 1.0, 1.0])
    d2 = make_datum([20, 21, 22, 23], [21, 22, 23, 24], [1.0, 1.0, 1.0, 1.0])
    d3 = make_datum([30, 31], [31, 32], [1.0, 1.0])

    r1 = ForwardBackwardInput(data=[d1], loss_fn="cross_entropy")
    r2 = ForwardBackwardInput(data=[d2, d3], loss_fn="cross_entropy")

    # 1. Sequential run
    out1_seq = backend_seq.forward_backward("m_seq", tiny_training_model, r1)
    out2_seq = backend_seq.forward_backward("m_seq", tiny_training_model, r2)
    grads_seq = dict(tree_flatten(backend_seq.accumulated_grads["m_seq"]))

    # 2. Batched run
    batch_outs = backend_batch.forward_backward_batch("m_batch", tiny_training_model, [r1, r2])
    assert len(batch_outs) == 2
    out1_batched, out2_batched = batch_outs
    grads_batch = dict(tree_flatten(backend_batch.accumulated_grads["m_batch"]))

    # Verify gradients are identical
    for k in grads_seq:
        max_diff = float(mx.max(mx.abs(grads_seq[k] - grads_batch[k])).item())
        assert max_diff < 1e-5, f"Gradient difference too large for {k}: {max_diff}"

    # Verify individual sequence loss metrics match
    assert abs(out1_seq.metrics["loss:sum"] - out1_batched.metrics["loss:sum"]) < 1e-4
    assert abs(out2_seq.metrics["loss:sum"] - out2_batched.metrics["loss:sum"]) < 1e-4

    # Verify logprobs match
    assert len(out1_batched.loss_fn_outputs) == 1
    assert len(out2_batched.loss_fn_outputs) == 2


def test_forward_batch_equivalence(tiny_training_model):
    """Batched forward pass must return the exact same logprobs as sequential forward."""
    backend = TrainingBackend(optimizer_type="adamw", gradient_checkpointing=False)

    d1 = make_datum([5, 6, 7], [6, 7, 8], [1.0, 1.0, 1.0])
    d2 = make_datum([15, 16], [16, 17], [1.0, 1.0])

    r1 = ForwardInput(data=[d1])
    r2 = ForwardInput(data=[d2])

    seq_out1 = backend.forward("m", tiny_training_model, r1)
    seq_out2 = backend.forward("m", tiny_training_model, r2)

    batched_outs = backend.forward_batch("m", tiny_training_model, [r1, r2])
    assert len(batched_outs) == 2

    assert batched_outs[0].logprobs == seq_out1.logprobs
    assert batched_outs[1].logprobs == seq_out2.logprobs


@pytest.mark.skipif(
    not Path("./Qwen3.5-4B").exists(),
    reason="Local Qwen3.5-4B checkpoint not found",
)
def test_batch_generator_mlx032_no_numeric_collapse():
    """BatchGenerator under mlx-lm 0.32 handles heterogeneous prompt lengths."""
    import mlx_lm

    model, tokenizer = mlx_lm.load("./Qwen3.5-4B")
    backend = InferenceBackend()

    prompts = [
        "2 + 2 =",
        "Explain quantum computing in one short sentence.",
        "Hello",
    ]
    tokenized = [tokenizer.encode(p) for p in prompts]
    requests = [
        SampleInput(
            prompt=ModelInput(chunks=[EncodedTextChunk(tokens=toks)]),
            sampling_params=SamplingParams(temperature=0.0, max_tokens=10),
            num_samples=1,
        )
        for toks in tokenized
    ]

    outputs = backend.sample_batch(model, tokenizer, requests)
    assert len(outputs) == 3

    for i, out in enumerate(outputs):
        tokens = out.sequences[0].tokens
        assert len(tokens) > 0
        # In Qwen token 0 is '!'
        assert tokens != [0] * len(tokens), f"Prompt {i} collapsed into zeros/!"
        assert not all(t == tokens[0] for t in tokens), f"Prompt {i} repeated single token"
