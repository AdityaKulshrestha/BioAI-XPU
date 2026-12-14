# XPU Migration Notes: Boltz (Boltz-1 / Boltz-2)

Port of `jwohlwend/boltz` (commit `b1ebfc4`) inference to an Intel Arc Pro B70 (XPU), without optimization.

**Contents**: 1. Folder layout, 2. Results, 3. Environment, 4. Code changes, 5. Issues, 6. Reproducing, 7. Limitations, 8. Profiling, 9. SDPA, 10. Accuracy eval, 12. Unitrace + compile, 13. Graph capture, 14. Summary and env flags, 15. Detailed PyTorch + unitrace analysis, 16. Copy/sync removal

## 1. Folder layout

```
boltz/
  boltz/   ported repo (git clone, commit b1ebfc4) + src/boltz/xpu.py
  venv/    Python 3.11 env, torch 2.15.0+xpu
  test/    example runs (out_prot, out_affinity, logs)
```
Weights/CCD cache: `~/.boltz` (mols.tar ~1.8 GB, boltz2_conf.ckpt, boltz2_aff.ckpt).

## 2. Results

Boltz-2, default settings, `--accelerator xpu --use_msa_server`:

| Example | Result | Time |
|---|---|---|
| `prot.yaml` (single protein) | pLDDT 0.889, pTM 0.858, no errors | model predict 13 s |
| `affinity.yaml` (protein + ligand, affinity head) | pLDDT 0.934, ipTM 0.886, affinity_pred_value 2.41 | 1 m 49 s total (incl. MSA server) |

Only smoke tests so far. No accuracy comparison against CUDA reference or a benchmark set was done; Boltz-1 model path and multi-sample/large complexes untested.

## 3. Environment

| Package | Version |
|---|---|
| torch | 2.15.0+xpu (`uv pip install torch --index-url https://download.pytorch.org/whl/xpu`) |
| pytorch-lightning | 2.5.0 (pinned by boltz; has no XPU accelerator) |
| boltz | editable install from `boltz/` with its pinned deps |

`cuequivariance` kernels (the `[cuda]` extra) are not installed; Boltz disables `use_kernels` automatically when CUDA is absent, so the plain PyTorch triangle ops run.

## 4. Code changes required for XPU

| Change | File | Detail |
|---|---|---|
| New single-device XPU accelerator | `src/boltz/xpu.py` (new) | `XPUAccelerator` + `SingleDeviceStrategy(xpu:0)`; bf16-mixed uses `MixedPrecision("bf16-mixed", "xpu")` (Lightning would otherwise pick CPU autocast) |
| `xpu` accelerator choice | `src/boltz/main.py` | `--accelerator xpu` added; Trainer built from `xpu_trainer_kwargs` |

Not changed (harmless on XPU): `torch.autocast("cuda", enabled=False)` blocks, `torch.cuda.empty_cache()` calls (no-ops without CUDA), training-only `device="cuda"` fallbacks.

## 5. Issues found

- Lightning 2.5.0 has no XPU accelerator, so `--accelerator gpu` falls to CPU. Fixed via section 4.
- Lightning log still says "GPU available: False" (cosmetic; it does not know about XPU).
- `torch.linalg.svd` (diffusionv2.py alignment) falls back to CPU; small cost.
- Examples referencing relative MSA paths (`ligand.yaml`) must be run from `boltz/boltz/`, not elsewhere.
- First run downloads ~2 GB+ of CCD data and weights (took ~10 min).

## 6. Reproducing

```bash
cd boltz && source venv/bin/activate
boltz predict boltz/examples/prot.yaml --accelerator xpu --use_msa_server --out_dir out
# for examples with relative msa paths:
cd boltz && boltz predict examples/ligand.yaml --accelerator xpu --use_msa_server
```

## 7. Limitations / open items

- Single XPU only (`--devices` > 1 / DDP not supported on the XPU path).
- Training/validation paths not ported.
- No accuracy or speed benchmark vs CUDA; Boltz-1 and cuEquivariance-equivalent kernels not evaluated.
- `pin_memory=True` in inference dataloaders is left as is.

## 8. Profiling (torch.profiler, Boltz-2 affinity.yaml, 2 passes)

Self XPU time 57.1 s. Top: `gemm_kernel` 37.7% (250k calls, ~86 us avg: many small GEMMs, launch-bound), `aten::copy_`/clone/dtype casts ~20%, fp32 softmax 7.3%, `repeat_interleave` ~4 s, LayerNorm 2.6%. CPU time (80.9 s) exceeds XPU time, so the run is host/launch-bound for small inputs. Full chrome trace is ~6 GB and export takes >15 min; not kept. Profiler script: `test/profile_boltz.py`.

## 9. Optimization attempted

`AttentionPairBias` (`model/layers/attentionv2.py`) now uses fp32 `scaled_dot_product_attention` with the pair bias + padding mask as additive mask (replaces einsum + softmax + einsum). Set `BOLTZ_XPU_NO_SDPA=1` for the original path.
Result: numerically equivalent (CA RMSD within 0.01 A) but no measurable speedup on 76-223 residue targets (model predict 12/14/19 s both ways; end-to-end ~45 s is mostly startup/model load). Not optimized further: bf16 attention would change numerics; `torch.compile` and cuEquivariance-style triangle kernels were not tried. Likely gains need larger complexes or fewer launches (fusion/compile).

## 10. Accuracy evaluation (`eval/`)

Small crystal-structure check, 1 sample, seed 42, 3 recycling steps, default 200 sampling steps, cached ColabFold MSAs. Metrics vs RCSB structures (Biopython CA superposition, ligand RMSD after protein superposition with optimal atom matching).

| Target | XPU CA RMSD | CPU CA RMSD | XPU pLDDT / CPU pLDDT | Ligand RMSD XPU / CPU |
|---|---|---|---|---|
| 1UBQ (ubiquitin) | 1.67 A | 1.93 A | 0.929 / 0.933 | n/a |
| 2LZM (T4 lysozyme) | 0.38 A | 0.38 A | 0.977 / 0.977 | n/a |
| 3PTB (trypsin + benzamidine) | 0.17 A | 0.14 A | 0.988 / 0.988 | 0.12 A / 0.24 A |

XPU and CPU agree (differences are within diffusion sampling noise; the 1UBQ gap is the crystal vs. solution/flexible-tail difference seen in both). CPU runs took ~10 min per target vs ~15 s model time on XPU.

**Not done:** the published Boltz-2 results (PDB test sets, CASP15, PoseBusters, FEP+/CASP16 affinity correlations) were not reproduced; they need the benchmark data and compute well beyond this session, so no claim of matching published scores is made. Boltz-2 affinity values for `affinity.yaml` were not compared with CPU either.

## 12. Unitrace (SYCL / Level Zero) and further optimization

unitrace 2.4.1 built from `pti-gpu/tools/unitrace` (`-DBUILD_WITH_MPI=0 -DBUILD_WITH_XPTI=0 -DBUILD_WITH_OPENCL=0 -DBUILD_WITH_OMP=0 -DBUILD_WITH_PERFETTO=0 -DUNITRACE_FETCH_THIRD_PARTY=ON`, no oneAPI install needed). Run: `unitrace -d -h -o ut.csv boltz predict ... --accelerator xpu` (3PTB, whole process, `eval/ut/`).

| Metric (3PTB, whole process) | Baseline | `BOLTZ_XPU_COMPILE=structure` |
|---|---|---|
| Total wall | 60.4 s | 65.3 s (cold-ish) |
| Device (kernel) time | 10.9 s (18%) | 10.2 s |
| L0 kernel launches | 373,553 (~5 us each) | 247,353 |
| `zeCommandListAppendMemoryCopy` | 5.9 s API time, 31k calls | n/a |
| `gemm_kernel` | 34% of device time, 115k calls | similar |

Findings: the GPU is idle most of the run. About half of the wall time is process startup (imports, CCD/ckpt load, `zeContextMakeMemoryResident` ~3 s, 129 module JITs ~0.6 s), and the predict phase is launch-bound (hundreds of thousands of tiny kernels). Device time is dominated by small oneDNN GEMMs, so kernel-level tuning has little left to give. Thread count (`OMP_NUM_THREADS` 4/16/512) made no difference. Only CPU fallback: `aten::_linalg_svd` (400 calls, ~56 ms CPU).

Optimization added: `BOLTZ_XPU_COMPILE=structure[,pairformer,msa,confidence]` applies in-place `torch.compile` (Inductor/Triton-XPU) after checkpoint load (`main.py`). Results (3PTB, 2 identical inputs in one run): structure-only gives ~10 s for the second sample vs ~19 s uncompiled; the first compile of a new input shape costs ~40 s (cached on disk afterwards). Accuracy is identical (CA RMSD / ligand RMSD / pLDDT unchanged on 1UBQ, 2LZM, 3PTB). Compiling all modules was slower (warm 61 s vs 35 s for 2 samples; cold 5.7 min). Use it for batches of same-size inputs; it is off by default. A harmless Triton `__del__` TypeError prints at exit.

**Is this optimal?** Not proven. unitrace shows the remaining headroom is in launch overhead and startup rather than any slow kernel; closing it would need fused XPU kernels (no cuEquivariance equivalent) or CUDA-graph-like capture, not attempted. Stall sampling (`--stall-sampling`) was not run.

## 13. Graph capture

- **Inductor `mode="reduce-overhead"`** (`BOLTZ_XPU_COMPILE_MODE=reduce-overhead`): Inductor skips graph capture on XPU ("multiple devices / CPU nodes"), so it gives no benefit.
- **Manual `torch.xpu.XPUGraph`** (`BOLTZ_XPU_GRAPH=1`, `model/modules/diffusionv2.py::_denoise_chunk`): the diffusion network forward is run eagerly for step 0, captured once per `sample()` call, and replayed for the remaining 199 steps. Falls back to eager if capture fails (it did not fail).

| Target | model predict, eager | XPUGraph | XPUGraph + compile(structure) |
|---|---|---|---|
| 1UBQ (76 res) | 12 s | 8 s | 16 s |
| 2LZM (164 res) | 14 s | 11 s | 19 s |
| 3PTB (223 res + lig) | 19 s | 17 s | 24 s |

Accuracy identical to eager (CA RMSD 1.677 / 0.383 / 0.173 A, ligand 0.118 A, same confidences). Best simple setting: `BOLTZ_XPU_GRAPH=1` alone (up to 1.5x on the model-predict phase; gain shrinks with size because the trunk, not diffusion, then dominates). Combining with `torch.compile` is slower. Trunk (pairformer/MSA) capture was not attempted: it runs once per recycle with varying work, so gains are smaller.

## 14. Summary and env flags, 15. Detailed PyTorch + unitrace analysis, 16. Copy/sync removal

**Bottom line: the optimizations are marginal.** Boltz-2 runs correctly on XPU out of the box with the section 4 changes; everything after is a small gain. Per-target model-predict time (3PTB, the largest tested): eager 19 s, SDPA 19 s (no change), compile(structure) ~10 s only on repeated same-shape inputs (40 s cold compile per new shape), XPUGraph 17 s. End-to-end runs stay ~42-50 s because ~30 s is startup. Unitrace shows the GPU is ~18% busy over the whole process: launch-bound small GEMMs and startup, not a slow kernel.

| Flag | Effect | Recommendation |
|---|---|---|
| `--accelerator xpu` | Required; uses `src/boltz/xpu.py` | Always |
| `BOLTZ_XPU_GRAPH=1` | XPUGraph replay of the diffusion network | On; up to 1.5x on small inputs, ~1.1x on 223 residues |
| `BOLTZ_XPU_COMPILE=structure` | In-place torch.compile of the score model | Only for batches of same-size inputs; do not combine with GRAPH |
| `BOLTZ_XPU_COMPILE_MODE` | compile mode; `reduce-overhead` is skipped by Inductor on XPU | Do not use |
| `BOLTZ_XPU_NO_SDPA=1` | Original einsum attention | Debug only; SDPA is numerically equivalent, speed-neutral |

Files changed: `src/boltz/xpu.py` (new), `main.py`, `model/layers/attentionv2.py`, `model/modules/diffusionv2.py`. Artifacts: `eval/` (accuracy scripts, per-run JSON in `eval/results/`), `eval/ut/` (unitrace CSVs), `test/profile_boltz.py`, `pti-gpu/` (unitrace build).

**Still open:** published Boltz-2 benchmark scores not reproduced; trunk (pairformer/MSA) graph capture, bf16 attention and startup-time reduction untried; stall sampling not run; multi-XPU and training unsupported.

## 15. Detailed profiling analysis (torch.profiler + unitrace)

Two views of the same workload, taken at different layers. Neither shows a single slow kernel; both show a launch/host-bound run.

### 15.1 Setup

| | torch.profiler | unitrace 2.4.1 |
|---|---|---|
| Layer | PyTorch ops (`aten::*`) + XPU kernels via Kineto | Level Zero API calls + device kernels + memory copies |
| Input | `affinity.yaml`, Boltz-2 incl. affinity pass (2 forward passes) | `3PTB` (223 residues + benzamidine), whole `boltz predict` process |
| Script / flags | `test/profile_boltz.py` (`ProfilerActivity.CPU, XPU`) | `unitrace -d -h -o ut.csv boltz predict ... --accelerator xpu` |
| Output kept | `test/profile_table_xpu.txt`, `profile_table_cpu.txt` | `eval/ut/ut_base.*.csv`, `ut_comp.*.csv` |

Chrome-trace export from torch.profiler produced a ~6 GB file and took more than 15 minutes, so it was killed and deleted; only the summary tables were kept. Unitrace was built from `pti-gpu/tools/unitrace` (`-DBUILD_WITH_MPI=0 -DBUILD_WITH_XPTI=0 -DBUILD_WITH_OPENCL=0 -DBUILD_WITH_OMP=0 -DBUILD_WITH_PERFETTO=0 -DUNITRACE_FETCH_THIRD_PARTY=ON`); no oneAPI install was needed. The two runs are different inputs, so absolute times are not comparable between them; shares and shapes are.

### 15.2 torch.profiler (op level)

Self CPU 80.9 s vs self XPU 57.1 s: the host spent more time than the device, so the run is host-bound.

| Op / kernel | XPU time | Share | Calls | Avg |
|---|---|---|---|---|
| `gemm_kernel` (oneDNN) | 21.5 s | 37.7% | 250,541 | 86 us |
| `aten::mm` | 6.5 s | 11.3% | 145,800 | 44 us |
| `aten::copy_` (CopyScalarFunc, fp32/bf16 casts) | 5.8 s | 10.2% | 204,331 | 29 us |
| softmax forward (`DispatchSoftmaxForwardKernelFunctor`) | 4.2 s | 7.3% | 13,664 | 307 us |
| `aten::repeat_interleave` | 3.9 s (total) | n/a | 17,217 | 225 us |
| `aten::addmm` | 2.6 s | 4.5% | 61,599 | 41 us |
| `aten::bmm` | 1.5 s | 2.5% | 42,336 | 35 us |
| LayerNorm | 1.5 s | 2.6% | 58,423 | 25 us |
| `aten::to` / `_to_copy` | 1.3 s (total) | n/a | 205,511 | 6 us |

Reading it:
- **GEMM dominates device time, but as ~250k small matmuls.** Average 40-86 us means the shapes are small (pair/token tensors with small channel dims), so each call under-fills the GPU.
- **Casts are a visible tax (about 20%).** Boltz keeps fp32 islands inside bf16 autocast (`torch.autocast("cuda", enabled=False)` blocks in attention, triangular ops, diffusion), so tensors are converted back and forth: 205k `aten::to` calls.
- **Softmax is the only individually heavy kernel** (307 us avg), from the fp32 attention path. Replacing the einsum/softmax with fused SDPA did not change end-to-end time, so it was not limiting.
- **`repeat_interleave` costs ~3.9 s** (pair bias and masks replicated per diffusion sample); at multiplicity 1 it is pure copy work.
- Only one CPU fallback: `aten::_linalg_svd`.

### 15.3 unitrace (Level Zero / kernel level, 3PTB, 60.4 s wall)

| Quantity | Value |
|---|---|
| Total wall | 60.4 s |
| Total device time (L0) | 10.9 s (**18%** of wall) |
| Total L0 API time | 13.1 s |
| Kernel launches (`zeCommandListAppendLaunchKernelWithArguments`) | 373,553, avg 5.0 us, 1.86 s total |
| Distinct kernels | 147; 103 of them average < 20 us |

Device time by kernel class (unitrace "Device Timing Summary", grouped by name):

| Class | Calls | Device time | Share | Avg |
|---|---|---|---|---|
| `gemm_kernel` | 114,650 | 3.68 s | 33.9% | 32 us |
| Elementwise (add, mul, sigmoid, silu, ...) | 186,181 | 2.57 s | 23.7% | 14 us |
| Copy / dtype cast kernels | 35,375 | 2.50 s | 23.0% | 71 us |
| Memory copies (M2D, D2M, D2D, H2D) | 31,076 | 0.98 s | 9.0% | 31 us |
| Softmax | 6,597 | 0.54 s | 5.0% | 82 us |
| LayerNorm | 28,339 | 0.42 s | 3.9% | 15 us |
| Other | 2,412 | 0.16 s | 1.5% | 67 us |

Where the host side goes (L0 API time, 13.1 s):

| API call | Calls | Time | Share | Meaning |
|---|---|---|---|---|
| `zeCommandListAppendMemoryCopy` | 31,076 | 5.85 s | 44.6% | Mostly M2D (12.3k calls, 0.70 s) and D2M (9.1k, 0.23 s) pageable copies; D2D 9.6k; H2D only 63 |
| `zeContextMakeMemoryResident` | 1,312 | 3.03 s | 23.1% | Weight/buffer residency at startup (2.3 ms each) |
| `zeCommandListAppendLaunchKernelWithArguments` | 373,553 | 1.86 s | 14.2% | Pure launch cost |
| `zeMemFreeExt` | 341 | 1.22 s | 9.3% | Frees (3.6 ms each; allocator churn / sync) |
| `zeModuleCreate` | 129 | 0.60 s | 4.5% | JIT/load of SYCL modules |
| `zeCommandListCreateImmediate` | 100 | 0.36 s | 2.7% | Queue creation |

### 15.4 What the two traces agree on

1. **The GPU is not the limit.** Device time is 18% of wall (unitrace) and CPU time exceeds XPU time (torch.profiler). Neither trace has a kernel that stands out as a target; the top item (GEMM) is hundreds of thousands of ~30-90 us calls.
2. **Launch overhead is the structural cost.** 373k launches in a 60 s run, plus 31k memory-copy submissions that take longer to submit (188 us avg) than a typical kernel runs. Any win must reduce call count (fusion, graphs, batching), not speed up kernels.
3. **~45-50% of wall time is not inference.** Python imports, CCD and checkpoint load, memory residency (3 s), module JIT (0.6 s), allocator frees (1.2 s). The model-predict phase is only 17-19 s of the 3PTB run.
4. **Dtype casting and fp32 islands are a real overhead** (copy/cast kernels 23% of device time in unitrace, ~20% in torch.profiler), inherent to Boltz's mixed-precision design.
5. **Copies between host and device exist but are small in volume** (H2D 63 calls). The M2D/D2M traffic comes from small `.item()` / `.cpu()` style syncs (2,874 `aten::_local_scalar_dense` calls, ~1.05 s CPU, in the sampling loop and loss helpers) rather than bulk data movement.
6. **The one CPU fallback is negligible:** `aten::_linalg_svd` (Kabsch alignment, 3x3 matrices), ~400 calls, ~56 ms CPU. No SYCL SVD kernel is used because the XPU backend does not wire up dense LAPACK ops like SVD; a closed-form 3x3 solve would remove it but would save well under 0.1 s.

### 15.5 How each optimization maps to the trace

| Change | Trace evidence it targets | Outcome |
|---|---|---|
| Fused SDPA attention | fp32 softmax 5-7% | No end-to-end change; not the bottleneck |
| `OMP_NUM_THREADS` 4/16/512 | host-bound | No change; the host work is the single Python thread |
| `torch.compile(structure)` | many small elementwise/cast kernels | Launches 373k -> 247k; second same-shape sample ~10 s vs ~19 s; 40 s cold compile per shape |
| `XPUGraph` of diffusion net | 200 repeated identical launches sequences | 12/14/19 s -> 8/11/17 s; gain shrinks as the trunk dominates |
| Compile + graph | n/a | Slower (16/19/24 s); do not combine |

### 15.6 Is this the optimum?

Not proven. The traces say kernel-level tuning has little left to give; the remaining headroom is in (a) launch count in the trunk (pairformer/MSA: not graph-captured), (b) casts from the fp32 islands (changing them would alter numerics), and (c) startup. Not done: unitrace `--stall-sampling` (so GEMM memory-vs-compute boundness is unknown), a Perfetto timeline inspection of host gaps (the chrome trace was too large/slow to export), and any batched multi-input run, where the fixed startup would amortize.

## 16. Copy / sync removal (second optimization round)

Hypothesis from the code read: fp32 weights are re-cast to bf16 on every call under inference autocast, per-step `repeat_interleave` copies run even at multiplicity 1, and `.item()` syncs happen every diffusion step. `test/profile_casts.py` (torch.profiler, `record_shapes`, 1UBQ) confirmed it: thousands of `aten::_to_copy` calls on weight-shaped tensors (`[128,128]`, `[384,384]`, `[1536,384]`, `[768,768]`) and 5,064 `repeat_interleave` of the `[1,16,76,76]` pair bias.

Changes (all on by default; `BOLTZ_XPU_OPT=0` restores the original behaviour for A/B runs):

| Change | File | Effect |
|---|---|---|
| bf16 weight cache for `nn.Linear` under no-grad XPU autocast | `xpu.py::enable_bf16_weight_cache` (called from `main.py`) | removes per-call weight casts for the 384/768/1536-wide layers (profile: `[384,384]` 2052 -> 0 casts) |
| Same cache for the triangle-attention `Linear` | `layers/triangular_attention/primitives.py`, `modules/utils.py::cached_cast` | |
| `rep_batch()`: skip `repeat_interleave` when multiplicity == 1 | `modules/utils.py`, `diffusionv2.py`, `encodersv2.py`, `transformersv2.py`, `attentionv2.py` | 5,064 copies of the pair bias removed |
| Sigma/gamma schedule moved to Python floats once | `diffusionv2.py::sample` | 3 `.item()` syncs per step -> 1 transfer per sample |

Benchmark (B70 node, same job, 2 repetitions each, seed 42, 1 sample, 3 recycles; results `eval/results/{base,opt2,opt2graph}_r*_xpu.json`). `model_s` is read from the progress bar (1 s resolution).

| Target | base wall / model | OPT wall / model | OPT + `BOLTZ_XPU_GRAPH=1` wall / model |
|---|---|---|---|
| 1UBQ | 36.0 / 11 s | 35.7 / 11 s (1.01x) | 32.3 / 7-8 s (1.11x wall, ~1.5x model) |
| 2LZM | 37.9 / 13 s | 36.7 / 13 s (1.03x) | 34.6 / 10 s (1.10x wall, 1.3x model) |
| 3PTB | 42.3 / 17 s | 41.5 / 16-17 s (1.02x) | 39.8 / 15 s (1.06x wall, 1.13x model) |

Accuracy (vs crystal structure; base -> OPT / OPT+graph):

| Target | CA RMSD (A) | Ligand RMSD (A) | pLDDT | pTM |
|---|---|---|---|---|
| 1UBQ | 1.677 -> 1.662 | n/a | 0.9292 -> 0.9290 | 0.9233 -> 0.9248 |
| 2LZM | 0.383 -> 0.384 | n/a | 0.9773 -> 0.9773 | 0.9449 -> 0.9449 |
| 3PTB | 0.173 -> 0.173 | 0.118 -> 0.123 | 0.9883 -> 0.9884 | 0.9912 -> 0.9912 |

OPT and OPT+graph give the same numbers. Differences (<= 0.015 A CA, 0.005 A ligand, <= 0.0015 pTM) are bit-level drift from different tensor layouts (the cached casts are value-identical to autocast's), amplified by the 200-step diffusion; both runs are deterministic and well inside sampling noise. No accuracy loss.

**Conclusion:** removing the copies and syncs is correct and safe but gives only ~1-3% (about 0-1 s per run). The run is bound by the sheer number of small kernel launches, not by the casts or syncs themselves, which matches section 15. The only change that moves the needle remains XPUGraph (`BOLTZ_XPU_GRAPH=1`, up to 1.5x on the model phase). Remaining ideas, not done: graph capture of the Pairformer/MSA trunk (static shapes per recycle), fusing triangle ops, and cutting the ~30 s startup (persistent server / batch inputs). Note also that `torch.autocast("cuda", enabled=False)` islands do not disable XPU autocast, so linears inside them still run in bf16; only explicit `.float()` casts are fp32.
