# GenMol on Intel XPU

[GenMol](https://github.com/NVIDIA-BioNeMo/genmol) (discrete-diffusion molecule generator) ported to run on Intel XPU
(validated on an Intel Arc Pro B70). Inference runs the model in bfloat16 and skips already-finished rows at each
diffusion step; training uses the XPU Lightning accelerator.

## Requirements
- Intel GPU with a working driver (`sycl-ls` lists the card)
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Internet access on first run: the checkpoint is downloaded from Hugging Face and cached in `~/.cache/huggingface`

## Setup
```bash
uv venv --python 3.10 && source .venv/bin/activate
uv pip install torch --torch-backend=xpu    # XPU build of PyTorch (>= 2.6)
uv pip install -r env/requirements.txt
uv pip install -e .
uv pip install scikit-learn==1.2.2     # must come last (soft conflict with bionemo-moco)
python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.device_count())"   # expect: ... True N
```
To use one card on a multi-GPU machine: `export ZE_AFFINITY_MASK=0`.

## Model weights
No checkpoint is stored in this repo. It is fetched automatically from Hugging Face, with no conversion needed
(the files are the original Lightning checkpoints):

| Model | Hugging Face repo | Config |
|---|---|---|
| GenMol V1 | [`nvidia/NV-GenMol-89M-v1`](https://huggingface.co/nvidia/NV-GenMol-89M-v1) | `hparams.yaml` |
| GenMol V2 | [`nvidia/NV-GenMol-89M-v2`](https://huggingface.co/nvidia/NV-GenMol-89M-v2) | `hparams_v2.yaml` |

`Sampler(...)` and the `model_path` field of the hparams files accept either a repo id or a local `.ckpt` path.
To download ahead of time: `hf download nvidia/NV-GenMol-89M-v1 --local-dir checkpoints`, then use `checkpoints/model.ckpt`.
Check the license terms in `LICENSE/` and on the model pages before use.

## Inference
Fragment-based generation (linker design, motif extension, scaffold decoration, superstructure generation,
one-step linker design). Prints validity, uniqueness, diversity, distance and quality per task:
```bash
python scripts/exps/frag/run.py -c hparams.yaml        # use hparams_v2.yaml for the V2 model
```
From Python:
```python
from genmol.sampler import Sampler
sampler = Sampler('nvidia/NV-GenMol-89M-v1')   # or a local .ckpt path
print(sampler.de_novo_generation(num_samples=10))
print(sampler.fragment_completion('c1ccccc1', num_samples=10))
```
Notes:
- Scoring uses TDC oracles (QED, SA). TDC downloads its SA table on first use; a copy is included in `oracle/`, so run from this directory.
- Sampling is stochastic: metrics vary slightly between runs.

## Accuracy
Mean over 3 seeds, all 10 fragment rows in `data/fragments.csv`, 100 samples each (V1 model, `hparams.yaml`).
Quality = QED >= 0.6 and SA <= 4. bf16 (this repo) vs. fp32 reference:

| Task | Validity | Uniqueness | Diversity | Distance | Quality |
|---|---|---|---|---|---|
| Linker design | 1.000 (1.000) | 0.822 (0.826) | 0.544 (0.541) | 0.560 (0.558) | 0.211 (0.216) |
| Motif extension | 0.834 (0.825) | 0.782 (0.789) | 0.618 (0.620) | 0.684 (0.683) | 0.288 (0.293) |
| Scaffold decoration | 0.967 (0.971) | 0.800 (0.808) | 0.586 (0.586) | 0.650 (0.650) | 0.305 (0.298) |
| Superstructure generation | 0.984 (0.980) | 0.810 (0.777) | 0.592 (0.588) | 0.767 (0.763) | 0.302 (0.311) |
| Linker design (one-step) | 0.164 (0.150) | 0.880 (0.843) | 0.519 (0.514) | 0.568 (0.569) | 0.040 (0.039) |

(fp32 values in parentheses.) Sampling time for 5 fragment rows x 5 tasks x 100 samples on one Arc Pro B70 is about 37 s.

## Training
By default the `datamol-io/safe-gpt` dataset is streamed from Hugging Face. Config: `configs/base.yaml`
(`trainer.accelerator: xpu`, devices = all visible XPUs).
```bash
python scripts/train.py wandb.name=my_run hydra.run.dir=ckpt/my_run
```
Own data: convert SMILES (one per line) to SAFE, then point `data` at the output file:
```bash
python scripts/preprocess_data.py smiles.txt data_safe.txt
python scripts/train.py data=data_safe.txt wandb.name=my_run hydra.run.dir=ckpt/my_run
```
Training code is ported (device/autocast changes only) but was not validated end to end on XPU.

## Changes vs. upstream GenMol (XPU port)
- `configs/base.yaml`: `trainer.accelerator: xpu`
- `scripts/train.py`: `torch.xpu.device_count`
- `src/genmol/model.py`: `autocast('xpu')`; bf16 forward used at inference
- `src/genmol/sampler.py`: checkpoint loaded on CPU then moved to `xpu`; bf16 inference; rows without masked tokens are skipped in each step
- `env/`: CUDA packages replaced by the XPU build of PyTorch
