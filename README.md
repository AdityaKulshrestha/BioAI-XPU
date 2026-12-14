# BioAI-XPU

Open-source biomolecular AI models ported to run on **Intel XPU** (Arc / Arc Pro GPUs, validated on Arc Pro B70 with PyTorch XPU wheels).
Each folder is self-contained, with its own `README.md`, setup script and environment.

| Model | Task | Architecture | Setup | Run |
|---|---|---|---|---|
| [`diffdock/`](diffdock) | Blind protein-ligand docking (DiffDock-L v1.1) | SE(3)-equivariant score model (e3nn tensor-product conv. layers, 11 layers) + confidence model, reverse diffusion over translation / rotation / torsions; ESM2-650M protein embeddings. Optimized SYCL fused tensor-product kernels, bf16 TP/MLP | `./setup_xpu.sh` | `./run_xpu.sh` |
| [`boltz/`](boltz) | Biomolecular structure + binding-affinity prediction (Boltz-1/2) | Pairformer trunk + diffusion structure module + confidence heads; bf16, fused SDPA attention, XPUGraph replay of the diffusion network | `./setup_xpu.sh` | `./run_xpu.sh examples/prot.yaml` |
| [`genmol/`](genmol) | Fragment-based molecule generation (NVIDIA GenMol v1/v2) | 89M-parameter masked discrete-diffusion BERT-style model over SAFE-encoded molecules; bf16 inference | see its README (`uv venv`, `uv pip install torch --torch-backend=xpu`, ...) | `python scripts/exps/frag/run.py -c hparams.yaml` |

### LLM / multimodal serving with vLLM-XPU
| Folder | Models | Task |
|---|---|---|
| [`vllm-nemotron/`](vllm-nemotron) | Nemotron-3-Nano-Omni-30B-A3B-Reasoning, llama-nemotron-rerank-vl-1b-v2, Nemotron-3-Embed-1B | multimodal chat (OCR), reranking, embeddings; includes validation and `vllm bench serve` benchmarks. See its README for run commands and results. |

## How to run the bio models
Each one is set up and run from inside its own folder; details, options and I/O formats are in the per-model README.
```bash
cd diffdock && ./setup_xpu.sh && ./run_xpu.sh                        # see diffdock/README.md
cd boltz    && ./setup_xpu.sh && ./run_xpu.sh examples/prot.yaml     # see boltz/README.md
cd genmol   # create the env as described in genmol/README.md, then:
python scripts/exps/frag/run.py -c hparams.yaml                      # see genmol/README.md
```

## Input and output formats

### DiffDock (`diffdock/`)
- **Input:** a CSV (`--protein_ligand_csv`) with columns `complex_name, protein_path, ligand_description, protein_sequence`
  - `protein_path`: PDB file (or leave empty and give `protein_sequence` for ESMFold)
  - `ligand_description`: SMILES string or a molecule file (`.sdf`, `.mol2`)
  - or single inputs via `--protein_path` and `--ligand_description`
- **Output:** `out/<complex_name>/rank<N>_confidence<score>.sdf`, one ligand pose per file, ranked by the confidence model (`rank1.sdf` = best). Common settings: `--samples_per_complex 10 --batch_size 10`.

### Boltz (`boltz/`)
- **Input:** YAML file (or a directory of YAMLs) listing `sequences` (`protein`, `dna`, `rna`, `ligand` by `smiles` or `ccd`), with optional `msa`, `constraints` (pocket, contact, bonds) and `properties` (`affinity`). FASTA is also accepted. MSAs come from the ColabFold server (`--use_msa_server`, enabled in `run_xpu.sh`) or a custom `.a3m`.
- **Output:** `out/boltz_results_<name>/predictions/<name>/` containing `<name>_model_N.cif` (mmCIF structure), `confidence_<name>_model_N.json` (confidence, pTM/ipTM, ...), `plddt_*.npz`, `pae_*.npz`, `pde_*.npz` and `affinity_*.json` when requested.

### GenMol (`genmol/`)
- **Input:** SMILES / SAFE fragments with attachment points (`[1*]`, `[11*]`, ...). `data/fragments.csv` has columns `name, smiles` plus one fragment column per task: `linker_design`, `motif_extension`, `scaffold_decoration`, `superstructure_generation`. Python API: `Sampler(...).de_novo_generation(n)`, `.fragment_completion(frag, n)`, `.fragment_linking(frag, n)`.
- **Output:** a list of generated SMILES strings. `scripts/exps/frag/run.py` prints validity, uniqueness, diversity, distance and quality (QED >= 0.6 and SA <= 4) per task.

## Quick start (any model)
```bash
cd <model>
./setup_xpu.sh            # builds ./venv, downloads weights where needed (genmol: follow its README)
ZE_AFFINITY_MASK=0 ./run_xpu.sh      # pick one card
```
Requires an Intel GPU with Level Zero drivers (`sycl-ls` should list the card) and `uv` (or Python 3.11).

## Repository layout notes
Virtual environments, model weights, SYCL build artifacts (`*.so`) and outputs are git-ignored and recreated by the setup scripts.
DiffDock's SYCL kernel is optional and built by `setup_xpu.sh` when oneAPI is available (`ONEAPI_VARS=/path/to/setvars.sh`); otherwise it runs the pure-PyTorch path.

Each model keeps its upstream license (see the `LICENSE` file in each folder).
