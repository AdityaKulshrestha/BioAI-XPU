# DiffDock-L on Intel XPU

[DiffDock-L](https://github.com/gcorso/DiffDock) (v1.1 weights, blind molecular docking) running on Intel Arc / Arc Pro GPUs
(validated on an Arc Pro B70, PyTorch 2.15 XPU). This is the optimized port: ~2.8x faster than the plain CUDA->XPU port.
The upstream README is kept in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

## Requirements
- Intel GPU with a working driver (`sycl-ls` lists the card), Level Zero runtime
- [uv](https://docs.astral.sh/uv/) (or Python 3.11 with `venv`)
- Optional, for the SYCL fused kernel: oneAPI DPC++ (`icpx`), built by `setup_xpu.sh`. Without it, `run_xpu.sh` falls back to the pure-PyTorch path automatically.
- Internet on first run (ESM2-650M weights are downloaded to `~/.cache/torch`)

## Setup
```bash
./setup_xpu.sh        # ./venv (Python 3.11, torch XPU wheel, requirements-xpu.txt); fetches v1.1 weights if missing; builds the SYCL kernel if oneAPI is found
# if oneAPI lives elsewhere: ONEAPI_VARS=/path/to/oneapi/setvars.sh ./setup_xpu.sh
```
Run `setup_xpu.sh` on a host where the GPU is visible if you want the final `XPU OK` check; installation itself works anywhere.

## Run
```bash
./run_xpu.sh                                   # example complexes in data/protein_ligand_example.csv -> ./out
./run_xpu.sh --protein_ligand_csv my.csv --out_dir my_out --samples_per_complex 10 --batch_size 10
./run_xpu.sh --protein_path prot.pdb --ligand "COc(cc1)ccc1C#N" --out_dir my_out
```
Arguments are passed to `inference.py` (CSV columns: `complex_name,protein_path,ligand_description,protein_sequence`).
Output: `out/<complex>/rank<N>_confidence<score>.sdf`, ranked by the confidence model.

Environment knobs:
| Variable | Effect |
|---|---|
| `ZE_AFFINITY_MASK=<n>` | pick one card |
| `NUMA_NODE=<n>` | pin to the NUMA node of the card (`numactl`), 1-4% faster |
| `DD_SAFE=1` | plain fp32 PyTorch path (no SYCL kernel, no bf16) |
| `DIFFDOCK_DEVICE=cpu` | force CPU |

`run_xpu.sh` enables the optimized path: `DD_FUSED, DD_SYCL, DD_BF16_TP, DD_FUSE_SCATTER, DD_FUSE_MLP, DD_NOSYNC, DD_GPUCROP, DD_PREFETCH=3`
(SYCL fused e3nn tensor product + scatter + MLP kernels, bf16 for the tensor product/weight MLP, sync-free helpers, on-device crop, CPU prefetch).

## What changed vs. upstream
- `torch.cuda` / `'cuda'` -> `torch.xpu` / `'xpu'`; `torch_scatter` / `torch_cluster` replaced by `utils/xpu_ops.py` (pure PyTorch)
- `models/fused_tp.py` + `models/sycl_tp/`: fused SYCL tensor-product kernels (optional; falls back to PyTorch)
- Remaining CPU fallback: 3x3 `linalg.svd` (done explicitly on CPU)
- `openfold` / `dllogger` / `torch-cluster` / `torch-scatter` are not needed

## Notes
- Accuracy on PoseBusters (92 complexes, 10 poses) is below NVIDIA's published numbers (Top-1 ~14% vs ~30%); the cause is not established, and the small `1a0q` example can also give large RMSD. Speed: ~1.5 poses/s end to end on one B70.
- Receptors over ~3000 residues are skipped by DiffDock.
- bf16 is used only in the tensor product and weight MLP; full-model bf16 produced NaNs.
