#!/usr/bin/env python3
"""
Create a smaller Hugging Face causal LLM by dropping transformer blocks and
optionally distilling the original model into the reduced-depth student.

The saved student is a normal Transformers checkpoint and can be loaded with:

    AutoModelForCausalLM.from_pretrained(OUTPUT_DIR)

Examples
--------
Compression only:

    python compress_llm.py \
        --teacher gpt2 \
        --output_dir ./gpt2_6_layer \
        --student_layers 6 \
        --compress_only

Compression + distillation:

    python compress_llm.py \
        --teacher gpt2 \
        --output_dir ./gpt2_6_layer_distilled \
        --student_layers 6 \
        --dataset wikitext \
        --dataset_config wikitext-2-raw-v1 \
        --max_train_samples 5000 \
        --epochs 1

Local text or JSON/JSONL data:

    python compress_llm.py \
        --teacher meta-llama/Llama-2-7b-hf \
        --output_dir ./llama2_reduced \
        --student_layers 16 \
        --train_file ./train.jsonl \
        --text_column text \
        --teacher_quantization 4bit \
        --bf16

This script performs depth compression. It does not claim that deleted layers
are mathematically invertible; information lost by a nonlinear network cannot
generally be recovered with a weight inverse.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
)


# Common decoder-block locations used by Hugging Face causal language models.
LAYER_PATHS: Tuple[str, ...] = (
    "model.layers",          # Llama, Mistral, Gemma, Qwen2
    "transformer.h",         # GPT-2, Falcon
    "model.decoder.layers",  # OPT
    "gpt_neox.layers",       # GPT-NeoX, Pythia
    "transformer.blocks",    # MPT-like implementations
)


@dataclass
class CompressionMetadata:
    teacher: str
    original_layers: int
    student_layers: int
    selected_teacher_layers: List[int]
    layer_path: str
    teacher_parameters: int
    student_parameters: int
    compression_ratio: float
    distillation_performed: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reduce a causal LLM's depth and optionally distill it."
    )
    parser.add_argument("--teacher", required=True, help="Teacher model name/path.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--student_layers",
        type=int,
        required=True,
        help="Number of transformer blocks in the student.",
    )
    parser.add_argument(
        "--compress_only",
        action="store_true",
        help="Transfer selected layers and save without distillation.",
    )

    data = parser.add_argument_group("training data")
    data.add_argument("--dataset", default="wikitext")
    data.add_argument("--dataset_config", default="wikitext-2-raw-v1")
    data.add_argument(
        "--train_file",
        default=None,
        help="Optional .txt, .json, or .jsonl file; overrides --dataset.",
    )
    data.add_argument("--dataset_split", default="train")
    data.add_argument("--text_column", default="text")
    data.add_argument("--max_train_samples", type=int, default=10_000)
    data.add_argument("--sequence_length", type=int, default=256)
    data.add_argument("--num_workers", type=int, default=2)

    train = parser.add_argument_group("distillation")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch_size", type=int, default=2)
    train.add_argument("--gradient_accumulation", type=int, default=8)
    train.add_argument("--learning_rate", type=float, default=5e-5)
    train.add_argument("--weight_decay", type=float, default=0.01)
    train.add_argument("--warmup_ratio", type=float, default=0.03)
    train.add_argument("--max_grad_norm", type=float, default=1.0)
    train.add_argument("--temperature", type=float, default=2.0)
    train.add_argument(
        "--hard_weight",
        type=float,
        default=0.5,
        help="Weight of next-token cross-entropy.",
    )
    train.add_argument(
        "--soft_weight",
        type=float,
        default=0.5,
        help="Weight of teacher/student logit KL divergence.",
    )
    train.add_argument(
        "--hidden_weight",
        type=float,
        default=0.0,
        help="Optional weight for selected hidden-state matching.",
    )
    train.add_argument("--log_every", type=int, default=10)
    train.add_argument("--save_every", type=int, default=0)

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    runtime.add_argument("--fp16", action="store_true")
    runtime.add_argument("--bf16", action="store_true")
    runtime.add_argument(
        "--teacher_quantization",
        choices=("none", "8bit", "4bit"),
        default="none",
        help="Optional bitsandbytes teacher quantization.",
    )
    runtime.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    runtime.add_argument("--trust_remote_code", action="store_true")
    runtime.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_by_path(root: Any, path: str) -> Any:
    value = root
    for component in path.split("."):
        value = getattr(value, component)
    return value


def find_layer_path(model: nn.Module) -> str:
    for path in LAYER_PATHS:
        try:
            layers = get_by_path(model, path)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return path
    raise ValueError(
        "Could not find the transformer block list. Supported paths: "
        + ", ".join(LAYER_PATHS)
    )


def layer_count_from_config(config: Any) -> int:
    for name in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(config, name, None)
        if isinstance(value, int):
            return value
    raise ValueError("The model config does not expose its number of layers.")


def set_layer_count(config: Any, number: int) -> None:
    changed = False
    for name in ("num_hidden_layers", "n_layer", "num_layers"):
        if hasattr(config, name):
            setattr(config, name, number)
            changed = True
    if not changed:
        raise ValueError("Could not set the number of layers in this config.")


def select_uniform_layers(original: int, target: int) -> List[int]:
    """Select target ordered indices, including the first and last blocks."""
    if not 1 <= target <= original:
        raise ValueError(
            f"student_layers must be between 1 and {original}; received {target}."
        )
    if target == original:
        return list(range(original))
    if target == 1:
        return [original - 1]

    # Rounded linspace can duplicate indices in edge cases, so repair it.
    candidates = [
        round(i * (original - 1) / (target - 1)) for i in range(target)
    ]
    selected: List[int] = []
    used = set()
    for index in candidates:
        if index not in used:
            selected.append(index)
            used.add(index)
    if len(selected) < target:
        for index in range(original):
            if index not in used:
                selected.append(index)
                used.add(index)
                if len(selected) == target:
                    break
        selected.sort()
    return selected


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_quantization_config(mode: str) -> Optional[Any]:
    if mode == "none":
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Teacher quantization requires a recent Transformers installation "
            "and bitsandbytes."
        ) from exc
    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_teacher(
    args: argparse.Namespace,
    quantization_mode: str,
    device: str,
) -> nn.Module:
    quantization_config = build_quantization_config(quantization_mode)
    kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
        kwargs["device_map"] = "auto"
    else:
        if args.bf16:
            kwargs["torch_dtype"] = torch.bfloat16
        elif args.fp16:
            kwargs["torch_dtype"] = torch.float16
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, **kwargs)
        return teacher.to(device)
    return AutoModelForCausalLM.from_pretrained(args.teacher, **kwargs)


def make_reduced_student(
    teacher: nn.Module,
    teacher_name: str,
    target_layers: int,
    trust_remote_code: bool,
    device: str,
    dtype: torch.dtype,
) -> Tuple[nn.Module, str, List[int]]:
    """
    Instantiate a standard smaller-depth model and copy non-block parameters
    plus uniformly selected teacher blocks into it.
    """
    layer_path = find_layer_path(teacher)
    teacher_layers = get_by_path(teacher, layer_path)
    selected = select_uniform_layers(len(teacher_layers), target_layers)

    student_config = copy.deepcopy(teacher.config)
    set_layer_count(student_config, target_layers)
    student_config.use_cache = False
    student = AutoModelForCausalLM.from_config(
        student_config, trust_remote_code=trust_remote_code
    )

    # Loading a remapped state dictionary avoids relying on architecture-
    # specific attribute names for embeddings, normalization and the LM head.
    teacher_state = teacher.state_dict()
    block_prefix = layer_path + "."
    student_state: Dict[str, Tensor] = {
        name: value
        for name, value in teacher_state.items()
        if not name.startswith(block_prefix)
    }
    for student_index, teacher_index in enumerate(selected):
        old_prefix = f"{block_prefix}{teacher_index}."
        new_prefix = f"{block_prefix}{student_index}."
        for name, value in teacher_state.items():
            if name.startswith(old_prefix):
                student_state[new_prefix + name[len(old_prefix) :]] = value

    incompatible = student.load_state_dict(student_state, strict=False)
    unexpected = [
        name for name in incompatible.unexpected_keys if not name.endswith(".attn.bias")
    ]
    if unexpected:
        print(f"Warning: unexpected transferred keys: {unexpected[:10]}")
    if incompatible.missing_keys:
        print(f"Warning: missing transferred keys: {incompatible.missing_keys[:10]}")

    # Re-establish tied input/output embeddings when the architecture uses them.
    student.tie_weights()
    student.to(device=device, dtype=dtype)
    return student, layer_path, selected


def load_raw_dataset(args: argparse.Namespace) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the 'datasets' package for distillation.") from exc

    if args.train_file:
        suffix = Path(args.train_file).suffix.lower()
        if suffix == ".txt":
            dataset = load_dataset(
                "text", data_files={"train": args.train_file}, split="train"
            )
        elif suffix in (".json", ".jsonl"):
            dataset = load_dataset(
                "json", data_files={"train": args.train_file}, split="train"
            )
        else:
            raise ValueError("--train_file must end in .txt, .json, or .jsonl.")
    else:
        dataset = load_dataset(
            args.dataset,
            args.dataset_config or None,
            split=args.dataset_split,
        )

    if args.text_column not in dataset.column_names:
        raise ValueError(
            f"Text column '{args.text_column}' not found. "
            f"Available columns: {dataset.column_names}"
        )
    limit = min(args.max_train_samples, len(dataset))
    return dataset.shuffle(seed=args.seed).select(range(limit))


def tokenize_dataset(
    dataset: Any,
    tokenizer: Any,
    text_column: str,
    sequence_length: int,
    num_workers: int,
) -> Any:
    """
    Concatenate documents and split them into fixed-length language-model
    blocks. This wastes fewer tokens than padding every source document.
    """
    columns = dataset.column_names

    def tokenize(batch: Dict[str, Sequence[Any]]) -> Dict[str, Any]:
        texts = [str(item) for item in batch[text_column] if item is not None]
        return tokenizer(texts, add_special_tokens=True, truncation=False)

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=columns,
        num_proc=num_workers if num_workers > 0 else None,
        desc="Tokenizing",
    )

    def group(batch: Dict[str, List[List[int]]]) -> Dict[str, List[List[int]]]:
        concatenated = {
            key: sum(batch[key], []) for key in batch.keys()
        }
        total = len(concatenated["input_ids"])
        total = (total // sequence_length) * sequence_length
        if total == 0:
            return {key: [] for key in concatenated}
        return {
            key: [
                values[i : i + sequence_length]
                for i in range(0, total, sequence_length)
            ]
            for key, values in concatenated.items()
        }

    return tokenized.map(
        group,
        batched=True,
        num_proc=num_workers if num_workers > 0 else None,
        desc="Packing sequences",
    )


def input_device(model: nn.Module, fallback: str) -> torch.device:
    """Find the embedding device, including accelerate-dispatched teachers."""
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, StopIteration):
        return torch.device(fallback)


def masked_kl_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    attention_mask: Tensor,
    temperature: float,
) -> Tensor:
    # A logit at position t predicts token t+1.
    student = student_logits[:, :-1, :].float() / temperature
    teacher = teacher_logits[:, :-1, :].float() / temperature
    mask = attention_mask[:, 1:].to(student.device, dtype=student.dtype)
    token_kl = F.kl_div(
        F.log_softmax(student, dim=-1),
        F.softmax(teacher, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    return (token_kl * mask).sum() / mask.sum().clamp_min(1.0) * temperature**2


def hidden_matching_loss(
    student_hidden: Sequence[Tensor],
    teacher_hidden: Sequence[Tensor],
    selected_teacher_layers: Sequence[int],
    attention_mask: Tensor,
) -> Tensor:
    losses: List[Tensor] = []
    # hidden_states[0] is the embedding output. Student hidden j+1 is matched
    # with the output of the teacher block that initialized student block j.
    for student_index, teacher_index in enumerate(selected_teacher_layers):
        student_value = student_hidden[student_index + 1].float()
        teacher_value = teacher_hidden[teacher_index + 1].float().to(
            student_value.device
        )
        mask = attention_mask.to(student_value.device, student_value.dtype)
        mask = mask.unsqueeze(-1)
        squared = (student_value - teacher_value).pow(2) * mask
        denominator = mask.sum().clamp_min(1.0) * student_value.shape[-1]
        losses.append(squared.sum() / denominator)
    return torch.stack(losses).mean()


def autocast_context(args: argparse.Namespace) -> Any:
    if not str(args.device).startswith("cuda"):
        return nullcontext()
    if args.bf16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if args.fp16:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def distill(
    teacher: nn.Module,
    student: nn.Module,
    tokenizer: Any,
    selected_teacher_layers: Sequence[int],
    args: argparse.Namespace,
) -> None:
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive.")
    if min(args.hard_weight, args.soft_weight, args.hidden_weight) < 0:
        raise ValueError("Distillation loss weights cannot be negative.")
    if args.hard_weight + args.soft_weight + args.hidden_weight == 0:
        raise ValueError("At least one distillation loss weight must be nonzero.")

    dataset = load_raw_dataset(args)
    dataset = tokenize_dataset(
        dataset,
        tokenizer,
        args.text_column,
        args.sequence_length,
        args.num_workers,
    )
    if len(dataset) == 0:
        raise ValueError(
            "The tokenized dataset is empty. Add more text or reduce "
            "--sequence_length."
        )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
    )

    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student.train()
    student.config.use_cache = False
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

    optimizer = AdamW(
        student.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(loader) / args.gradient_accumulation)
    total_updates = max(1, args.epochs * updates_per_epoch)
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps, total_updates
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=args.fp16 and str(args.device).startswith("cuda")
    )
    teacher_device = input_device(teacher, args.device)
    student_device = input_device(student, args.device)
    optimizer.zero_grad(set_to_none=True)
    global_update = 0

    for epoch in range(args.epochs):
        running = {"total": 0.0, "hard": 0.0, "soft": 0.0, "hidden": 0.0}
        micro_steps = 0

        for batch_index, batch in enumerate(loader):
            student_batch = {
                key: value.to(student_device, non_blocking=True)
                for key, value in batch.items()
            }
            teacher_batch = {
                "input_ids": batch["input_ids"].to(
                    teacher_device, non_blocking=True
                ),
                "attention_mask": batch["attention_mask"].to(
                    teacher_device, non_blocking=True
                ),
            }
            need_hidden = args.hidden_weight > 0

            with torch.inference_mode():
                teacher_output = teacher(
                    **teacher_batch,
                    output_hidden_states=need_hidden,
                    use_cache=False,
                )

            with autocast_context(args):
                student_output = student(
                    **student_batch,
                    output_hidden_states=need_hidden,
                    use_cache=False,
                )
                hard_loss = student_output.loss
                soft_loss = masked_kl_divergence(
                    student_output.logits,
                    teacher_output.logits.to(student_output.logits.device),
                    student_batch["attention_mask"],
                    args.temperature,
                )
                hidden_loss = student_output.logits.new_zeros(())
                if need_hidden:
                    hidden_loss = hidden_matching_loss(
                        student_output.hidden_states,
                        teacher_output.hidden_states,
                        selected_teacher_layers,
                        student_batch["attention_mask"],
                    )
                total_loss = (
                    args.hard_weight * hard_loss
                    + args.soft_weight * soft_loss
                    + args.hidden_weight * hidden_loss
                )
                scaled_loss = total_loss / args.gradient_accumulation

            scaler.scale(scaled_loss).backward()
            micro_steps += 1
            for name, value in (
                ("total", total_loss),
                ("hard", hard_loss),
                ("soft", soft_loss),
                ("hidden", hidden_loss),
            ):
                running[name] += float(value.detach())

            last_batch = batch_index + 1 == len(loader)
            should_update = (
                micro_steps % args.gradient_accumulation == 0 or last_batch
            )
            if not should_update:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_update += 1

            if global_update % args.log_every == 0 or global_update == 1:
                denominator = max(1, micro_steps)
                print(
                    f"epoch={epoch + 1} update={global_update}/{total_updates} "
                    f"loss={running['total'] / denominator:.4f} "
                    f"hard={running['hard'] / denominator:.4f} "
                    f"soft={running['soft'] / denominator:.4f} "
                    f"hidden={running['hidden'] / denominator:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e}"
                )
                running = {key: 0.0 for key in running}
                micro_steps = 0

            if args.save_every > 0 and global_update % args.save_every == 0:
                checkpoint = Path(args.output_dir) / f"checkpoint-{global_update}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                student.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)


def validate_args(args: argparse.Namespace) -> None:
    if args.fp16 and args.bf16:
        raise ValueError("Choose only one of --fp16 and --bf16.")
    if args.student_layers <= 0:
        raise ValueError("--student_layers must be positive.")
    if args.sequence_length < 2:
        raise ValueError("--sequence_length must be at least 2.")
    if args.batch_size <= 0 or args.gradient_accumulation <= 0:
        raise ValueError("Batch size and gradient accumulation must be positive.")
    if args.epochs <= 0 and not args.compress_only:
        raise ValueError("--epochs must be positive during distillation.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.teacher,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    # Quantized state dictionaries do not have the same tensor representation
    # as ordinary Linear weights. When quantized distillation is requested,
    # briefly load a regular CPU teacher to initialize the student, release it,
    # and then reload the inference-only teacher in quantized form.
    initialization_device = (
        "cpu" if args.teacher_quantization != "none" else args.device
    )
    print(f"Loading teacher for student initialization: {args.teacher}")
    teacher = load_teacher(args, "none", initialization_device)
    original_layers = len(get_by_path(teacher, find_layer_path(teacher)))
    if args.student_layers >= original_layers:
        raise ValueError(
            f"Teacher has {original_layers} layers; choose fewer student layers."
        )

    if args.bf16:
        student_dtype = torch.bfloat16
    elif args.fp16:
        student_dtype = torch.float16
    else:
        student_dtype = torch.float32

    print(
        f"Building {args.student_layers}-layer student from "
        f"{original_layers}-layer teacher."
    )
    student, layer_path, selected = make_reduced_student(
        teacher,
        args.teacher,
        args.student_layers,
        args.trust_remote_code,
        args.device,
        student_dtype,
    )
    teacher_parameters = count_parameters(teacher)
    student_parameters = count_parameters(student)
    ratio = teacher_parameters / student_parameters
    print(f"Selected teacher blocks: {selected}")
    print(
        f"Parameters: teacher={teacher_parameters:,}, "
        f"student={student_parameters:,}, reduction={ratio:.2f}x"
    )

    if not args.compress_only and args.teacher_quantization != "none":
        print(
            f"Reloading frozen teacher with "
            f"{args.teacher_quantization} quantization for distillation."
        )
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        teacher = load_teacher(
            args, args.teacher_quantization, args.device
        )

    if not args.compress_only:
        distill(teacher, student, tokenizer, selected, args)

    student.config.use_cache = True
    student.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    metadata = CompressionMetadata(
        teacher=args.teacher,
        original_layers=original_layers,
        student_layers=args.student_layers,
        selected_teacher_layers=selected,
        layer_path=layer_path,
        teacher_parameters=teacher_parameters,
        student_parameters=student_parameters,
        compression_ratio=ratio,
        distillation_performed=not args.compress_only,
    )
    with (output_dir / "compression_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(asdict(metadata), handle, indent=2)
    print(f"Saved smaller model to: {output_dir}")


if __name__ == "__main__":
    main()
