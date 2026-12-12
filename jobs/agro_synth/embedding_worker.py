# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
from pathlib import Path


def dependencies() -> dict:
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer, Qwen3Config

    if not (
        Qwen3Config.model_type == "qwen3"
        and callable(AutoModel.from_pretrained)
        and callable(AutoTokenizer.from_pretrained)
    ):
        raise RuntimeError("Embedding runtime lacks Qwen3 support")
    return {"numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__}


def encode(request: dict, output: Path) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    versions = dependencies()
    config = request["config"]
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(config["cpu_threads"])
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(f"Embedding model {config['model']}@{config['revision']} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], padding_side="left")
    model = (
        AutoModel.from_pretrained(
            config["model"],
            revision=config["revision"],
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    pieces: list[tuple[int, list[int]]] = []
    token_counts = []
    for index, text in enumerate(request["texts"]):
        tokens = tokenizer.encode(text, add_special_tokens=True)
        if not tokens:
            raise ValueError("Empty embedding input")
        token_counts.append(len(tokens))
        for offset in range(0, len(tokens), config["max_input_tokens"]):
            pieces.append((index, tokens[offset : offset + config["max_input_tokens"]]))
    totals: dict[int, np.ndarray] = {}
    weights: dict[int, int] = {}
    position = 0
    with torch.inference_mode():
        while position < len(pieces):
            batch = [pieces[position]]
            position += 1
            longest = len(batch[0][1])
            while position < len(pieces):
                next_length = max(longest, len(pieces[position][1]))
                if next_length * (len(batch) + 1) > config["batch_tokens"]:
                    break
                batch.append(pieces[position])
                position += 1
                longest = next_length
            inputs = tokenizer.pad({"input_ids": [part for _, part in batch]}, padding=True, return_tensors="pt").to(
                device
            )
            hidden = model(**inputs, use_cache=False).last_hidden_state[:, -1, :].float()
            vectors = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
            for (index, tokens), vector in zip(batch, vectors, strict=True):
                totals[index] = totals.get(index, np.zeros_like(vector)) + len(tokens) * vector
                weights[index] = weights.get(index, 0) + len(tokens)
            print(f"Embedding segments: {position}/{len(pieces)}", flush=True)
    matrix = np.stack([totals[i] / weights[i] for i in range(len(request["texts"]))])
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, matrix.astype(np.float32), allow_pickle=False)
    temporary.replace(output)
    report = {
        "model": config["model"],
        "revision": config["revision"],
        "device": device,
        "dtype": str(dtype),
        "versions": versions,
        "texts": len(token_counts),
        "segments": len(pieces),
        "input_tokens": sum(token_counts),
        "max_text_tokens": max(token_counts, default=0),
        "long_text_policy": "Token-complete segments; token-weighted mean of normalized segment embeddings, normalized again. No text truncation.",
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pinned Qwen embeddings, using the model runtime rather than the isolated DD environment"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(dependencies()))
        return
    if args.input is None or args.output is None:
        parser.error("--input and --output are required")
    encode(json.loads(args.input.read_text()), args.output)


if __name__ == "__main__":
    main()
