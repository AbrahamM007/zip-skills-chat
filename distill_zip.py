#!/usr/bin/env python3
"""Pack Qwen2 MLX LoRAs as GGUF and evaluate them with the ZIP adapter worker."""

import argparse
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from adapter_zip import chat_prompt, swap_and_generate, worker_session
from distill_examples import TASKS


LAYERS = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.up_proj": "ffn_up",
    "mlp.gate_proj": "ffn_gate",
    "mlp.down_proj": "ffn_down",
}


def export_gguf(source, destination, skill):
    import gguf
    import mlx.core as mx
    import numpy as np

    config = json.loads((source / "adapter_config.json").read_text())
    settings = config["lora_parameters"]
    weights = mx.load(str(source / "adapters.safetensors"))
    if config["fine_tune_type"] != "lora" or not weights:
        raise ValueError("Expected a standard nonempty MLX LoRA checkpoint.")
    writer = gguf.GGUFWriter(destination, "qwen2")
    try:
        writer.add_type("adapter")
        writer.add_name(skill)
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", settings["rank"] * settings["scale"])
        for key, tensor in sorted(weights.items()):
            match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.(lora_[ab])", key)
            if not match or match[2] not in LAYERS:
                raise ValueError(f"Unsupported LoRA tensor {key}")
            layer, module, part = match.groups()
            rank_axis = 1 if part == "lora_a" else 0
            if tensor.ndim != 2 or tensor.shape[rank_axis] != settings["rank"]:
                raise ValueError(f"Unexpected dimensions for {key}")
            # MLX stores A as [in, rank] and B as [rank, out].
            array = np.ascontiguousarray(np.array(tensor.astype(mx.float16)).T)
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite weights in {key}")
            writer.add_tensor(f"blk.{layer}.{LAYERS[module]}.weight.{part}", array)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def pack(args):
    manifest = {
        "name": args.name,
        "base": "Qwen2.5-0.5B-Instruct Q4_K_M",
        "base_sha256": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        "training_base": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "teacher": args.teacher,
        "skills": {
            skill: {
                "adapter": f"{skill}.gguf",
                "system": instruction,
                "codes": {code: definition for code, (definition, _) in labels.items()},
            }
            for skill, (instruction, labels) in TASKS.items()
        },
    }
    with tempfile.TemporaryDirectory(prefix="gguf-skills-") as workdir:
        sources = {"routing": args.routing, "priority": args.priority}
        members = []
        for skill, source in sources.items():
            destination = Path(workdir) / f"{skill}.gguf"
            export_gguf(source, destination, f"{args.name} {skill}")
            members.append(destination)
        with ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=6) as library:
            for member in members:
                library.write(member, member.name)
            if args.license:
                library.write(args.license, "LICENSE")
            library.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def evaluate(args):
    with worker_session(args) as (worker, archive, buffer, header):
        print(json.dumps(header), flush=True)
        manifest = json.loads(archive.read("manifest.json"))
        active = None
        for skill in TASKS:
            skill_info = manifest["skills"][skill]
            instruction = skill_info["system"]
            rules = "\n".join(f"{name}: {rule}" for name, rule in skill_info["codes"].items())
            tests = read_jsonl(args.data / skill / "held-out.jsonl")
            for mode in ("base", "base_with_rules", "adapter"):
                current_instruction = instruction
                if mode == "base_with_rules":
                    current_instruction += "\n" + rules
                target = skill if mode == "adapter" else None
                for item in tests:
                    prompt = chat_prompt(current_instruction, item["message"])
                    row = swap_and_generate(worker, archive, buffer, active, target, prompt, args.log)
                    print(json.dumps(row | {
                        "skill": skill, "mode": mode, **item, "worker_pid": worker.pid,
                        "correct": row["response"] == item["expected"],
                    }), flush=True)
                    active = target
        skill = "routing"
        item = read_jsonl(args.data / skill / "held-out.jsonl")[0]
        prompt = chat_prompt(manifest["skills"][skill]["system"], item["message"])
        row = swap_and_generate(worker, archive, buffer, active, skill, prompt, args.log)
        print(json.dumps(row | {
            "skill": skill, "mode": "return_to_first_adapter", **item, "worker_pid": worker.pid,
            "correct": row["response"] == item["expected"],
        }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packaging = commands.add_parser("pack")
    for name in ("archive", "routing", "priority"):
        packaging.add_argument(name, type=Path)
    packaging.add_argument("--teacher", default="Qwen2.5-7B-Instruct Q4_K_M")
    packaging.add_argument("--name", default="Support Skills")
    packaging.add_argument("--license", type=Path)
    assessing = commands.add_parser("eval")
    for name in ("worker", "model", "libs", "archive", "data"):
        assessing.add_argument(name, type=Path)
    assessing.add_argument("--threads", type=int, default=2)
    assessing.add_argument("--log", type=Path, default=Path("distilled-worker.log"))
    args = parser.parse_args()
    if args.command == "pack":
        pack(args)
    else:
        evaluate(args)
