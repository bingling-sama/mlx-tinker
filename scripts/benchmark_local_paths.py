"""Compare local inference, training, and Tinker future latency across checkouts."""

import argparse
import asyncio
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import mlx.core as mx
from huggingface_hub import snapshot_download

from mlx_tinker.api.server import create_app
from mlx_tinker.backend.mlx_backend import MLXBackend
from mlx_tinker.config import EngineConfig
from mlx_tinker.types import (
    AdamParams,
    CreateModelInput,
    Datum,
    EncodedTextChunk,
    ForwardBackwardInput,
    LoraConfig,
    ModelInput,
    OptimStepInput,
    SampleInput,
    SamplingParams,
    TensorData,
)


def prompt(tokens):
    return ModelInput(chunks=[EncodedTextChunk(tokens=tokens)])


def sample(tokens, count=1, output=1):
    return SampleInput(
        prompt=prompt(tokens), num_samples=count,
        sampling_params=SamplingParams(temperature=0, max_tokens=output),
    )


def datum(tokens, generated=None, advantage=1.0):
    data = {"target_tokens": TensorData(data=tokens[1:], dtype="int64")}
    if generated:
        count = len(generated["tokens"])
        data["advantages"] = TensorData(data=[0.] * (len(tokens) - 1 - count) + [advantage] * count,
                                        dtype="float32")
        data["logprobs"] = TensorData(
            data=[0.] * (len(tokens) - 1 - count) + generated["logprobs"], dtype="float32"
        )
    return Datum(model_input=prompt(tokens[:-1]), loss_fn_inputs=data)


async def api_bench(config, repeats):
    app = create_app(config)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://benchmark", timeout=None,
    ) as client:
        async def post(route, data):
            response = await client.post(f"/api/v1/{route}", json=data)
            response.raise_for_status()
            return response.json()

        async def submit(route, data):
            future = await post(route, data)
            while True:
                result = await post("retrieve_future", {"request_id": future["request_id"]})
                if result.get("type") != "try_again":
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    return result

        async def rollout(tokens, output):
            result = await submit("asample", sample(tokens, output=output).model_dump())
            return result["sequences"][0]

        await rollout([100, 101], 1)
        idle = []
        delays = random.Random(24)
        for i in range(max(12, repeats)):
            await asyncio.sleep(delays.uniform(.003, .105))
            start = perf_counter()
            await rollout([110 + i, 111], 1)
            idle.append(perf_counter() - start)

        async def staggered(i):
            async def one(j):
                await asyncio.sleep(.025 * j)
                start = perf_counter()
                result = await rollout([1000 + 16 * i + j] + [40 + j] * 127, 48)
                return perf_counter() - start, result

            start = perf_counter()
            results = await asyncio.gather(*(one(j) for j in range(4)))
            elapsed = perf_counter() - start
            count = sum(len(result["tokens"]) for _, result in results)
            return elapsed, [latency for latency, _ in results], count

        await staggered(0)
        waves = [await staggered(i + 1) for i in range(repeats)]
        latencies = sorted(t for _, times, _ in waves for t in times)
        return {
            "idle_ms": [round(x * 1000, 3) for x in idle],
            "staggered_samples": [
                {"wall_ms": round(t * 1000, 3), "tokens": n} for t, _, n in waves
            ],
            "staggered_p95_ms": round(latencies[math.ceil(len(latencies) * .95) - 1] * 1000, 3),
        }


def backend_bench(config, repeats):
    backend = MLXBackend(config)
    try:
        mx.random.seed(123)
        backend.create_model("student", CreateModelInput(lora_config=LoraConfig(rank=4)))
        tokenizer = backend.tokenizers["student"]
        tokens = tokenizer.encode("The agent reads a repository and runs its tests. " * 300)
        backend.sample("student", sample(tokens[:32]))
        prefix_runs = []
        group_runs = []
        for i in range(repeats):
            shared = [2700 + i] + tokens[:2047]
            turn = sample(shared)
            start = perf_counter()
            backend.sample("student", turn)
            cold = perf_counter() - start
            start = perf_counter()
            follow_up = backend.sample("student", sample(shared + tokens[2048:2112]))
            warm = perf_counter() - start
            prefix_runs.append({
                "cold_ms": round(cold * 1000, 3), "warm_ms": round(warm * 1000, 3),
                "token": follow_up.sequences[0].tokens[0],
                "logprob": follow_up.sequences[0].logprobs[0],
            })
            start = perf_counter()
            group = backend.sample("student", sample([7000 + i] + tokens[:1023], 4, 16))
            group_runs.append({
                "wall_ms": round((perf_counter() - start) * 1000, 3),
                "tokens": sum(len(row.tokens) for row in group.sequences),
            })

        workloads = {"uniform": [256] * 4, "ragged": [32, 64, 128, 768], "large_batch": [384] * 4}
        training = {}
        for name, lengths in workloads.items():
            request = ForwardBackwardInput(
                data=[datum(tokens[16 * i:16 * i + n + 1]) for i, n in enumerate(lengths)],
                loss_fn="cross_entropy",
            )
            runs = []
            for i in range(repeats + 1):
                mx.synchronize()
                mx.reset_peak_memory()
                start = perf_counter()
                result = backend.forward_backward("student", request)
                model = backend.models["student"]
                opt = backend.optim_step("student", OptimStepInput(
                    adam_params=AdamParams(learning_rate=1e-4)
                ))
                mx.eval(model.trainable_parameters())
                mx.synchronize()
                wall = perf_counter() - start
                if i > 0:
                    runs.append({
                        "wall_ms": round(wall * 1000, 3),
                        "tokens_per_sec": round(sum(lengths) / wall, 1),
                        "peak_mib": round(mx.get_peak_memory() / 1024**2, 1),
                        "loss": result.metrics["loss:sum"],
                        "grad_norm": opt.metrics["grad_norm:mean"],
                    })
            training[name] = runs
        return {"prefix": prefix_runs, "group": group_runs, "training": training}
    finally:
        backend.close()


def ppo_bench(config, repeats):
    backend = MLXBackend(config)
    try:
        mx.random.seed(123)
        backend.create_model("student", CreateModelInput(lora_config=LoraConfig(rank=4)))
        tokenizer = backend.tokenizers["student"]
        context = tokenizer.encode(
            "A patient gardener observes a different seedling every morning. "
            "Describe one unexpected change in a short story about the garden."
        )
        runs = []
        for i in range(repeats + 1):
            inputs = [11000 + i] + context
            request = SampleInput(
                prompt=prompt(inputs), num_samples=4,
                sampling_params=SamplingParams(temperature=0.8, seed=123 + i, max_tokens=24),
            )
            start = perf_counter()
            rollouts = backend.sample("student", request)
            data = [
                datum(inputs + seq.tokens, seq.model_dump(), advantage)
                for seq, advantage in zip(rollouts.sequences, (-1., -.5, .5, 1.), strict=True)
            ]
            result = backend.forward_backward(
                "student", ForwardBackwardInput(data=data, loss_fn="ppo")
            )
            opt = backend.optim_step(
                "student", OptimStepInput(adam_params=AdamParams(learning_rate=1e-4))
            )
            mx.eval(backend.models["student"].trainable_parameters())
            mx.synchronize()
            if i:
                runs.append({
                    "wall_ms": round((perf_counter() - start) * 1000, 3),
                    "loss": result.metrics["loss:sum"],
                    "grad_norm": opt.metrics["grad_norm:mean"],
                    "rollout_tokens": sum(len(seq.tokens) for seq in rollouts.sequences),
                })
        return runs
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("api", "backend", "ppo", "all"), default="all")
    parser.add_argument("--qwen-logprob-chunk-threshold", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"model": args.model, "repeats": args.repeats}
    path = snapshot_download(args.model, local_files_only=True)
    with TemporaryDirectory() as tmp:
        config = EngineConfig(
            base_model=path, checkpoints_base=Path(tmp) / "checkpoints",
            database_path=Path(tmp) / "queue.db",
            qwen_logprob_chunk_threshold=args.qwen_logprob_chunk_threshold,
        )
        if args.mode in {"backend", "all"}:
            result["backend"] = backend_bench(config, args.repeats)
        if args.mode in {"ppo", "all"}:
            result["ppo"] = ppo_bench(config, args.repeats)
        if args.mode in {"api", "all"}:
            config.kv_cache_bits = None
            result["api"] = asyncio.run(api_bench(config, args.repeats))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
