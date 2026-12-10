> **Official repository:** [ntuliuteam/BitsMoE](https://github.com/ntuliuteam/BitsMoE). From 7 December 2026, BitsMoE is released under the [NTU license](LICENSE) for non-commercial use.

# BitsMoE: Cost-Aware Bit Allocation in Spectral Space for MoE LLM Quantization

<p align="center">
  <img src="assets/bitsmoe-logo.png" alt="BitsMoE Logo" width="250">
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2606.00079"><img src="https://img.shields.io/badge/arXiv-2606.00079-b31b1b.svg" alt="Paper"></a>
    <a href="https://huggingface.co/zjiayu064"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow" alt="Models"></a>
    <a href="https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html"><img src="https://img.shields.io/badge/Paper%20License-arXiv%20non--exclusive%201.0-lightgrey.svg" alt="Paper License"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-NTU%20(non--commercial)-blue.svg" alt="Code License"></a>
</p>

<p align="center">
  <b><a href="#news">🔥 News</a></b> •
  <b><a href="#overview">🔍 Overview</a></b> •
  <b><a href="#preparation">🧩 Preparation</a></b> •
  <b><a href="#environment">🛠️ Environment</a></b> •
  <b><a href="#models">📦 Models</a></b> •
  <b><a href="#evaluation-config">⚙️ Evaluation Config</a></b> •
  <b><a href="#citation">📌 Citation</a></b>
</p>

---

<a id="news"></a>

## 🔥 News

- **[2026/10/04]** 🎉 BitsMoE now supports [vLLM inference](#vllm-inference), including multi-GPU inference, evaluation, and OpenAI-compatible serving.
- **[2026/10/04]** 🚀 We released a [1.6-bit checkpoint](#models) of Qwen/Qwen3-235B-A22B-Instruct-2507.
- **[2026/09/27]** 🚀 We released BitsMoE, along with its inference code and [2-bit model checkpoints](#models).

<a id="overview"></a>

## 🔍 Overview

**BitsMoE** is a cost-aware mixed-precision quantization framework for Mixture-of-Experts (MoE) LLMs. Assigning one bit-width to an entire expert or linear block overlooks differences among the directions within it. Shared-basis Spectral Decomposition (SSD) separates a basis shared across experts from expert-specific spectral components, which serve as fine-grained quantization units. The shared basis is quantized to 8-bit precision, while the expert-specific spectral directions receive component-wise bit-widths.

Factorized Quantization Cost Modeling (FQCM) estimates each component's cost from its intrinsic spectral importance, activation-dependent importance, and bit-width-dependent distortion. BitsMoE uses these costs in a global integer linear program (ILP) to assign bit-widths under a fixed memory budget, then groups and packs the quantized directions for GPU inference.

<p align="center">
  <img src="assets/BitsMoE.png" alt="BitsMoE Framework" width="100%">
</p>
<p align="center"><i>Figure 1. BitsMoE pipeline: SSD extracts a shared basis and expert-specific components; FQCM estimates quantization costs; an ILP allocates bit-widths.</i></p>

### ✨ Key Contributions

- **🧠 Shared-basis Spectral Decomposition (SSD).** SSD captures structure shared across experts and exposes expert-specific spectral components as fine-grained quantization units.
- **🎯 Factorized Quantization Cost Modeling (FQCM).** FQCM approximates component-wise quantization costs from expected routing-weighted output reconstruction loss by combining intrinsic spectral importance, activation-dependent importance, and bit-width-dependent distortion.
- **📊 Global bit allocation.** An ILP assigns a bit-width to each spectral component to minimize total modeled quantization cost under a fixed memory budget.
- **⚡ Measured accuracy and efficiency.** In the paper's 2-bit Qwen3-30B-A3B evaluation, BitsMoE reaches 64.29% average accuracy across seven tasks, 2.80 percentage points above GEMQ. It achieves 16.47× faster end-to-end offline quantization than GEMQ and up to 6.46× the decode throughput of GPTQ under the reported benchmark settings.

<a id="preparation"></a>

## Preparation

```bash
git submodule update --init --recursive
curl -LsSf https://astral.sh/uv/install.sh | sh
```

<a id="environment-compatibility"></a>

## Environment Compatibility

- **CUDA Toolkit 12.8** (`nvcc -V` should show `release 12.8`)
- **GCC / G++ ≥ 12.0**
- Tested and recommended: **GCC/G++ 14.2.0**
- **Python 3.12** is recommended
- **vLLM backend** requires `vllm==0.11.0`
- Other compiler/CUDA/Python combinations are currently not tested

<a id="environment"></a>

## Environment

Choose **one** method below.

### One-command install (**Recommended**):

```bash
bash scripts/install_env.sh
conda activate bitsmoe
```

### Manual install:

```bash
conda create -n bitsmoe python=3.12 -y
conda activate bitsmoe
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install packaging ninja psutil
uv pip install vllm==0.11.0
uv pip install flash-attn --no-build-isolation
uv pip install flash-linear-attention --no-build-isolation
uv pip install --no-binary=causal-conv1d "git+https://github.com/Dao-AILab/causal-conv1d.git" --no-build-isolation
cd bitsmoe/evaluation/lm_eval
uv pip install -e .
cd ../../..
uv pip install -e . --no-build-isolation
```

<a id="quick-start"></a>

## Quick Start

By default, models are downloaded from Hugging Face (Transformers cache).

Stream a short response from the Qwen3-30B-A3B BitsMoE checkpoint:

```bash
bitsmoe demo
```

### vLLM inference

The adapter requires `vllm==0.11.0` and detects the model architecture from the checkpoint:

```python
from bitsmoe_vllm import LLM
from vllm import SamplingParams

if __name__ == "__main__":
    llm = LLM("/path/to/checkpoint")
    outputs = llm.generate(
        ["The capital of France is"],
        SamplingParams(temperature=0, max_tokens=64),
    )
    print(outputs[0].outputs[0].text)
```

For multiple GPUs, pass `tensor_parallel_size` and set the memory budget as needed:

```python
llm = LLM(
    "/path/to/checkpoint",
    tensor_parallel_size=2,
    gpu_memory_utilization=0.90,
)
```

To start an OpenAI-compatible server:

```bash
bitsmoe-vllm serve /path/to/checkpoint --tensor-parallel-size 2
```

### vLLM evaluation

Use the same `bitsmoe eval` command and select `vllm` in YAML:

```yaml
lm_eval:
  enable: true
  model: vllm
  model_args:
    pretrained: /path/to/checkpoint
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.90
  batch_size: auto
  tasks:
    - gsm8k
ppl:
  enable: false
```

```bash
bitsmoe eval --config /path/to/eval.yaml
```

To use the provided Qwen3-30B-A3B-Base-BitsMoE-2bit configuration with a local checkpoint:

```bash
bitsmoe eval --config configs/qwen3moe/eval.yaml \
    --model_path /path/to/checkpoint --tasks gsm8k
```

`--config` is required. Set `lm_eval.model` to `hf` to use Transformers. The separate `ppl` section runs Transformers perplexity evaluation, regardless of the lm-eval backend.

<a id="models"></a>

## 📦 Models


| Base Model | Experts-Precision | Hugging Face Repo | Access Link |
| --- | --- | --- | --- |
| deepseek-ai/DeepSeek-V2-Lite | 2-bit | `zjiayu064/DeepSeek-V2-Lite-BitsMoE-2bit` | [🤗 zjiayu064/DeepSeek-V2-Lite-BitsMoE-2bit](https://huggingface.co/zjiayu064/DeepSeek-V2-Lite-BitsMoE-2bit) |
| Qwen/Qwen3-30B-A3B-Base | 2-bit | `zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit` | [🤗 zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit](https://huggingface.co/zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit) |
| Qwen/Qwen3-Next-80B-A3B-Instruct | 2-bit | `zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit` | [🤗 zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit](https://huggingface.co/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit) |
| Qwen/Qwen3-235B-A22B-Instruct-2507 | 1.6-bit | `zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit` | [🤗 zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit](https://huggingface.co/zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit) |

<a id="evaluation-config"></a>

## Evaluation Config (`eval.yaml`)

The main runtime configuration is in:

- `configs/deepseekv2/eval.yaml`
- `configs/qwen3moe/eval.yaml`
- `configs/qwen3next/eval.yaml`

The configurations provide examples using released Hugging Face checkpoints. `configs/qwen3moe/eval.yaml` is a Qwen3-30B-A3B-Base example; set `--model_path` to the checkpoint path or model ID you want to evaluate. Adjust `tensor_parallel_size`, the memory budget, and the chat-template setting for your model and available GPUs.

These fields follow the usage of [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness):

- `lm_eval.model`: backend type (`vllm` or `hf`)
- `lm_eval.model_args`: model constructor arguments (for example `pretrained`, `dtype`)
- `lm_eval.tasks`: benchmark task list
- `lm_eval.apply_chat_template`: whether to apply chat template
- `lm_eval.batch_size`: batch size or `auto`
- `lm_eval.extra_args`: extra `lm-eval` flags
- `ppl`: Transformers perplexity evaluation settings
- `runtime.seed`: random seed

Select tasks supported by the installed lm-evaluation-harness, such as `gsm8k`, `mmlu`, `hellaswag`, `winogrande`, `openbookqa`, or `mathqa`.

<a id="quantization"></a>

## Quantization

This repository is currently **inference-only**.

- Released now: runtime kernels, model patching logic, and 2-bit and 1.6-bit checkpoints for evaluation/inference.
- Not released yet: end-to-end quantization/preprocessing pipeline.

Planned open-source items:

- Quantization configs and reproducible command examples
- Calibration/data preparation workflow
- Validation report (quality and efficiency deltas)

Status: **Coming soon**.

## License

- Code repository: [NTU license](LICENSE), non-commercial use, from 7 December 2026. Copies obtained before that date keep the license they were obtained under.
- Third-party code: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Paper (arXiv): arXiv.org perpetual, non-exclusive license 1.0

<a id="citation"></a>

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{zhao2026bitsmoecostawarebitallocation,
      title={BitsMoE: Cost-Aware Bit Allocation in Spectral Space for MoE LLM Quantization},
      author={Jiayu Zhao and Zihan Teng and Minhao Fan and Tianrui Ma and Wentao Ren and Song Chen and Weichen Liu},
      year={2026},
      eprint={2606.00079},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.00079},
}
```
