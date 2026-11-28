"""Stress test: MLX QLoRA vs HuggingFace PEFT training equivalence.

Compares loss curves and learned adapters from the same starting adapter
weights. HF uses NF4-rounded weights and MLX uses its affine 4-bit weights.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.stress.conftest import skip_insufficient_ram

pytestmark = [pytest.mark.stress, skip_insufficient_ram]

NUM_TRAIN_STEPS = 4
LORA_RANK = 8
LORA_ALPHA = 16.0
LEARNING_RATE = 1e-4
MAX_SEQ_LEN = 32


def _prepare_training_data(tokenizer, texts: list[str], max_len: int = MAX_SEQ_LEN):
    """Prepare training data as (input_ids, target_ids, loss_mask) tuples."""
    batches = []
    for text in texts:
        tokens = tokenizer.encode(text, truncation=True, max_length=max_len)
        if len(tokens) < 10:
            continue
        input_ids = tokens[:-1]
        target_ids = tokens[1:]
        loss_mask = [1.0] * len(target_ids)
        batches.append((input_ids, target_ids, loss_mask))
    return batches


class TestQLoRAEquivalence:
    """Compare MLX QLoRA training dynamics vs HF PEFT QLoRA."""

    def test_training_equivalence(self, shared_tokenizer, wikipedia_dataset, model_name):
        samples = _prepare_training_data(shared_tokenizer, wikipedia_dataset)
        assert samples, "Not enough training data"
        # Use the same examples throughout so the first and last losses are comparable.
        training_data = [samples[0]] * NUM_TRAIN_STEPS

        # Run HF PEFT training
        hf_losses, initial_adapters, hf_adapter_weights = self._train_hf_peft(
            model_name, training_data
        )

        # Run MLX QLoRA training
        mlx_losses, mlx_adapter_weights = self._train_mlx_qlora(
            model_name, training_data, initial_adapters
        )

        # === Compare loss curves ===
        assert len(hf_losses) == len(mlx_losses) == NUM_TRAIN_STEPS

        hf_arr = np.array(hf_losses)
        mlx_arr = np.array(mlx_losses)

        # Pearson correlation
        correlation = np.corrcoef(hf_arr, mlx_arr)[0, 1]
        print("\n=== QLoRA Training Equivalence ===")
        print(f"  HF losses:  {hf_arr.round(4).tolist()}")
        print(f"  MLX losses: {mlx_arr.round(4).tolist()}")
        print(f"  Correlation: {correlation:.6f}")

        assert correlation > 0.99, f"Loss curve correlation {correlation} < 0.99"

        # Use a fixed scale across the curve, including steps with near-zero loss.
        max_loss_gap = np.max(np.abs(hf_arr - mlx_arr))
        assert max_loss_gap < 0.1 * hf_arr[0], f"Maximum loss gap: {max_loss_gap:.4f}"

        # Both should be decreasing
        assert hf_losses[-1] < hf_losses[0], "HF loss should decrease"
        assert mlx_losses[-1] < mlx_losses[0], "MLX loss should decrease"

        # === Compare adapter weights ===
        assert hf_adapter_weights.keys() == mlx_adapter_weights.keys()
        assert len(hf_adapter_weights) >= 4
        for key, hf_w in hf_adapter_weights.items():
            mlx_w = mlx_adapter_weights[key]
            assert hf_w.shape == mlx_w.shape, key
            assert np.isfinite(hf_w).all() and np.any(hf_w), key
            assert np.isfinite(mlx_w).all() and np.any(mlx_w), key

        # NF4 and affine 4-bit perturb the frozen weights differently. Compare
        # the aggregate update, while checking that every adapter participated.
        hf_update = np.concatenate([w.ravel() for w in hf_adapter_weights.values()])
        mlx_update = np.concatenate([mlx_adapter_weights[k].ravel() for k in hf_adapter_weights])
        hf_norm = np.linalg.norm(hf_update)
        mlx_norm = np.linalg.norm(mlx_update)
        cosine = np.dot(hf_update, mlx_update) / (hf_norm * mlx_norm)
        norm_ratio = mlx_norm / hf_norm
        assert cosine > 0.3, f"Adapter update cosine: {cosine:.4f}"
        assert 0.85 < norm_ratio < 1.15, f"Adapter update norm ratio: {norm_ratio:.4f}"

    def _train_hf_peft(self, model_name, training_data):
        """Run QLoRA training using HuggingFace PEFT."""
        import torch
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        # Load 4-bit quantized model
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        # Keep the frozen NF4-rounded base weights and avoid unpacking them on every step.
        model.dequantize()

        # Apply LoRA
        peft_config = PeftLoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = get_peft_model(model, peft_config)
        model.train()
        adapters = {
            name.split(".layers.", 1)[1]: module
            for name, module in model.named_modules()
            if hasattr(module, "lora_A") and hasattr(module, "lora_B")
        }
        initial_adapters = {
            name: module.lora_A["default"].weight.detach().float().numpy().T.copy()
            for name, module in adapters.items()
        }

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )

        losses = []
        for step in range(NUM_TRAIN_STEPS):
            input_ids, target_ids, loss_mask = training_data[step]
            input_t = torch.tensor([input_ids], dtype=torch.long)
            target_t = torch.tensor([target_ids], dtype=torch.long)
            mask_t = torch.tensor([loss_mask], dtype=torch.float32)

            logits = model(input_t, use_cache=False).logits.float()
            losses_per_token = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), target_t.flatten(), reduction="none"
            )
            loss = (losses_per_token * mask_t.flatten()).sum() / mask_t.sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            losses.append(loss.item())

        # Extract adapter weights
        adapter_weights = {
            name: module.lora_B["default"].weight.detach().float().numpy().T
            for name, module in adapters.items()
        }

        return losses, initial_adapters, adapter_weights

    def _train_mlx_qlora(self, model_name, training_data, initial_adapters):
        """Run QLoRA training using MLX."""
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx_lm import load

        from mlx_tinker.backend.lora_manager import LoRAManager
        from mlx_tinker.types import LoraConfig

        model, _ = load(model_name)
        lora_config = LoraConfig(
            rank=LORA_RANK,
            alpha=LORA_ALPHA,
            train_attn=True,
            train_mlp=True,
        )

        manager = LoRAManager()
        model = manager.apply_qlora(model, lora_config, quantize_bits=4, quantize_group_size=64)
        adapters = {
            name.split(".layers.", 1)[1]: module
            for name, module in model.named_modules()
            if hasattr(module, "lora_a") and hasattr(module, "lora_b")
        }
        assert adapters.keys() == initial_adapters.keys()
        for name, module in adapters.items():
            module.lora_a = mx.array(initial_adapters[name])

        optimizer = optim.AdamW(
            learning_rate=LEARNING_RATE,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            bias_correction=True,
        )

        losses = []
        for step in range(NUM_TRAIN_STEPS):
            input_ids_list, target_ids_list, loss_mask_list = training_data[step]
            input_ids = mx.array(input_ids_list)[None, :]
            targets = mx.array(target_ids_list, dtype=mx.int32)[None, :]
            loss_mask = mx.array(loss_mask_list, dtype=mx.float32)[None, :]

            def loss_fn(model):
                logits = model(input_ids).astype(mx.float32)
                seq_len = min(logits.shape[1], targets.shape[1])
                log_probs = logits[:, :seq_len] - mx.logsumexp(
                    logits[:, :seq_len], axis=-1, keepdims=True
                )
                target_lp = mx.take_along_axis(
                    log_probs, targets[:, :seq_len, None].astype(mx.int32), axis=-1
                ).squeeze(-1)
                masked = -target_lp * loss_mask[:, :seq_len]
                return masked.sum() / mx.maximum(loss_mask[:, :seq_len].sum(), 1.0)

            loss_and_grad = nn.value_and_grad(model, loss_fn)
            loss_val, grads = loss_and_grad(model)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss_val)

            losses.append(loss_val.item())

        # Extract adapter weights
        adapter_weights = {
            name: np.array(module.lora_b.astype(mx.float32))
            for name, module in adapters.items()
        }

        return losses, adapter_weights
