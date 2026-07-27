# Morph
# Depth-Compressed LLM with Knowledge Distillation

`llm.py` creates a smaller Hugging Face causal language model by removing
transformer blocks and optionally distilling knowledge from the original model
into the reduced-depth student.

The saved student is a standard Transformers checkpoint, so it can be loaded
with `AutoModelForCausalLM.from_pretrained(...)`.

## Main Features

- Reduces the number of transformer blocks while preserving the model's hidden
  size, vocabulary, attention structure, embeddings, and language-model head.
- Uniformly selects blocks across the teacher's depth, including late layers.
- Copies compatible teacher weights into a newly initialized student model.
- Supports compression without training.
- Supports knowledge distillation using:
  - next-token cross-entropy loss;
  - teacher–student KL-divergence loss;
  - optional hidden-state matching loss.
- Accepts Hugging Face datasets or local TXT, JSON, and JSONL training files.
- Supports FP16, BF16, gradient checkpointing, and 4-bit or 8-bit teacher
  quantization.
- Saves the student, tokenizer, optional intermediate checkpoints, and
  compression metadata.

## How It Works

1. Load the teacher model and tokenizer.
2. Locate the model's transformer-block list.
3. Select the requested number of teacher blocks at approximately uniform
   depths.
4. Create a student configuration with fewer blocks.
5. Copy embeddings, normalization layers, the language-model head, and the
   selected transformer blocks into the student.
6. Optionally train the student to reproduce the teacher's behavior.
7. Save the final model as a normal Hugging Face checkpoint.

For example, reducing a 12-layer teacher to 6 layers selects blocks spread
across the original network instead of retaining only its first six blocks.

## Supported Model Structures

The script recognizes common decoder-block locations used by:

- Llama, Mistral, Gemma, and Qwen2;
- GPT-2 and Falcon;
- OPT;
- GPT-NeoX and Pythia;
- MPT-like models.

Other architectures may work if their block list uses one of the supported
attribute paths. Encoder-only and encoder–decoder models are not supported.

## Requirements

- Python 3.9 or newer
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets for distillation
- Accelerate for large-model loading and automatic device placement
- Safetensors
- BitsAndBytes only when using 4-bit or 8-bit teacher quantization

Install the standard dependencies:

```bash
pip install torch transformers datasets accelerate safetensors
```

For quantized teacher inference:

```bash
pip install bitsandbytes
```

Some gated Hugging Face models, including Llama models, require accepting the
model license and authenticating first:

```bash
huggingface-cli login
```

## Quick Start

### 1. Compression Only

Create a 6-layer GPT-2 student without additional training:

```bash
python llm.py \
  --teacher gpt2 \
  --output_dir ./gpt2_6_layer \
  --student_layers 6 \
  --compress_only
```

This is the fastest mode. The selected blocks inherit teacher weights, but the
student is not trained to compensate for the removed layers.

### 2. Compression with Distillation

Compress GPT-2 and distill it on WikiText:

```bash
python llm.py \
  --teacher gpt2 \
  --output_dir ./gpt2_6_layer_distilled \
  --student_layers 6 \
  --dataset wikitext \
  --dataset_config wikitext-2-raw-v1 \
  --max_train_samples 5000 \
  --sequence_length 256 \
  --epochs 1 \
  --batch_size 2 \
  --gradient_accumulation 8
```

### 3. Local TXT Data

The text loader expects one training example per nonempty line:

```bash
python llm.py \
  --teacher gpt2 \
  --output_dir ./gpt2_local_distilled \
  --student_layers 6 \
  --train_file ./train.txt \
  --text_column text \
  --epochs 1
```

### 4. Local JSONL Data

Example `train.jsonl`:

```json
{"text": "The first training document."}
{"text": "The second training document."}
```

Run:

```bash
python llm.py \
  --teacher meta-llama/Llama-2-7b-hf \
  --output_dir ./llama2_reduced \
  --student_layers 16 \
  --train_file ./train.jsonl \
  --text_column text \
  --teacher_quantization 4bit \
  --bf16
```

## Distillation Objective

The total training loss is

```text
total_loss =
    hard_weight   × next_token_cross_entropy
  + soft_weight   × teacher_student_KL
  + hidden_weight × hidden_state_MSE
```

The default weights are:

```text
hard_weight   = 0.5
soft_weight   = 0.5
hidden_weight = 0.0
temperature   = 2.0
```

The hard loss teaches the student from the original tokens. The soft loss
teaches it to approximate the teacher's complete next-token probability
distribution. Hidden-state matching is optional because it increases memory
usage substantially.

Example with hidden-state matching:

```bash
python llm.py \
  --teacher gpt2 \
  --output_dir ./gpt2_hidden_distilled \
  --student_layers 6 \
  --hidden_weight 0.1 \
  --hard_weight 0.45 \
  --soft_weight 0.45
```

## Important Arguments

### Model and Output

| Argument | Description |
| --- | --- |
| `--teacher` | Required Hugging Face model name or local teacher checkpoint. |
| `--output_dir` | Required destination for the student checkpoint. |
| `--student_layers` | Required number of transformer blocks in the student. It must be smaller than the teacher depth. |
| `--compress_only` | Skip distillation and save the initialized student directly. |
| `--trust_remote_code` | Permit model-specific code supplied by the model repository. Use only for repositories you trust. |

### Training Data

| Argument | Default | Description |
| --- | ---: | --- |
| `--dataset` | `wikitext` | Hugging Face dataset name. |
| `--dataset_config` | `wikitext-2-raw-v1` | Optional dataset configuration. |
| `--dataset_split` | `train` | Dataset split used for distillation. |
| `--train_file` | None | Local `.txt`, `.json`, or `.jsonl` file. Overrides `--dataset`. |
| `--text_column` | `text` | Column containing training text. |
| `--max_train_samples` | `10000` | Maximum number of shuffled source examples. |
| `--sequence_length` | `256` | Token length of each packed training sequence. |
| `--num_workers` | `2` | Worker processes used for preprocessing and loading. |

### Optimization

| Argument | Default | Description |
| --- | ---: | --- |
| `--epochs` | `1` | Number of distillation epochs. |
| `--batch_size` | `2` | Per-step batch size. |
| `--gradient_accumulation` | `8` | Micro-batches accumulated before each optimizer update. |
| `--learning_rate` | `5e-5` | Initial AdamW learning rate. |
| `--weight_decay` | `0.01` | AdamW weight decay. |
| `--warmup_ratio` | `0.03` | Fraction of updates used for learning-rate warmup. |
| `--max_grad_norm` | `1.0` | Gradient-clipping threshold. |
| `--temperature` | `2.0` | Temperature used by KL distillation. |
| `--hard_weight` | `0.5` | Weight of next-token cross-entropy. |
| `--soft_weight` | `0.5` | Weight of teacher–student KL divergence. |
| `--hidden_weight` | `0.0` | Weight of hidden-state matching. |
| `--log_every` | `10` | Optimizer-update interval for training logs. |
| `--save_every` | `0` | Optimizer-update interval for checkpoints; `0` disables intermediate saves. |

### Runtime and Memory

| Argument | Default | Description |
| --- | ---: | --- |
| `--device` | CUDA if available, otherwise CPU | Student training device. |
| `--fp16` | Off | Use FP16 model weights and CUDA autocasting. |
| `--bf16` | Off | Use BF16 model weights and CUDA autocasting. |
| `--teacher_quantization` | `none` | Load the frozen distillation teacher in `none`, `8bit`, or `4bit` mode. |
| `--gradient_checkpointing` | On | Trade additional computation for lower student activation memory. |
| `--no-gradient_checkpointing` | — | Disable gradient checkpointing. |
| `--seed` | `13` | Random seed for sampling and PyTorch. |

Do not enable `--fp16` and `--bf16` together.

## Output Files

The output directory contains a standard Transformers checkpoint, typically:

```text
output_dir/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── compression_metadata.json
```

The exact tokenizer files depend on the teacher model. When `--save_every` is
positive, the directory may also contain `checkpoint-N/` subdirectories.

`compression_metadata.json` records:

- teacher identifier;
- original and student layer counts;
- selected teacher-block indices;
- internal layer path;
- teacher and student parameter counts;
- parameter compression ratio;
- whether distillation was performed.

## Loading the Student

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = "./gpt2_6_layer_distilled"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir)

inputs = tokenizer("Artificial intelligence can", return_tensors="pt")

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
    )

print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

## Evaluating Compression

Compression ratio alone does not establish model quality. Compare teacher and
student on held-out data using at least:

- next-token accuracy;
- negative log-likelihood and perplexity;
- teacher–student prediction agreement;
- teacher-to-student KL divergence;
- generation quality on representative prompts;
- tokens per second;
- peak CPU and GPU memory;
- downstream task accuracy, if applicable.

Always evaluate on examples that were not used for distillation.

## Memory Recommendations

- Start with `--sequence_length 128` and `--batch_size 1` for large models.
- Increase `--gradient_accumulation` to preserve the effective batch size.
- Use `--bf16` on compatible modern GPUs; it is generally more numerically
  stable than FP16.
- Use `--teacher_quantization 4bit` when the full teacher does not fit in GPU
  memory.
- Leave `--hidden_weight 0` when memory is limited.
- Keep gradient checkpointing enabled for large students.

Quantization applies to the frozen teacher used during distillation. The saved
student itself remains a normal floating-point Transformers checkpoint.

## Limitations

- The method compresses model depth only; it does not reduce hidden width,
  attention-head count, vocabulary size, or feed-forward dimensions.
- Removing nonlinear layers loses information. The operation is not a
  mathematical inverse of the teacher network.
- Distillation can recover part of the lost quality but does not guarantee that
  the student will match the teacher.
- Student training still requires teacher inference for every batch.
- Hidden-state matching assumes compatible teacher and student hidden
  dimensions.
- Architectures with unsupported transformer-block paths require code changes.
- Models using unusual sharding, custom modules, or tied parameters should be
  validated carefully after transfer.

## Troubleshooting

### CUDA out of memory

Reduce `--batch_size` and `--sequence_length`, increase
`--gradient_accumulation`, enable 4-bit teacher quantization, and keep hidden
matching disabled.

### Dataset text column not found

Set `--text_column` to an existing dataset field. The error message lists the
available columns.

### Empty tokenized dataset

Provide more text or reduce `--sequence_length`. Documents are concatenated and
then divided into complete fixed-length blocks.

### Model block list not found

The architecture does not expose its transformer blocks through one of the
supported paths. Add its decoder-block attribute path to `LAYER_PATHS`.

### Quantization fails

Confirm that `bitsandbytes`, Transformers, Accelerate, the CUDA runtime, and the
GPU driver are mutually compatible. Quantized loading normally requires a CUDA
GPU.

## Reproducibility

The script seeds Python and PyTorch with `--seed`. Exact reproducibility can
still vary across GPU architectures, CUDA versions, library versions, mixed
precision settings, and parallel data-processing configurations.

For research results, record the complete command, package versions, hardware,
dataset revision, model revision, random seed, and generated
`compression_metadata.json`.

