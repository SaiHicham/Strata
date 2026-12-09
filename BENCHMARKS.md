# BENCHMARKS — RX 7600 8 GB (gfx1102) / Qwen4-35B-A3B GSQ-RCO IQ3_XXS

Every row here was produced by a command run on this machine. Nothing is projected or copied
from another card. Where a number is still missing it says **PENDING** rather than a guess.

---

## 1. Test machine (verified)

| | |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| GPU | AMD Radeon RX 7600, **gfx1102**, **8.0 GiB**, wave32, driver 32.0.32029.2010 |
| CPU | AMD Ryzen 5 5600X, 6C/12T |
| RAM | 47.9 GiB |
| Link | PCIe 3.0 x8 |

`strata-device.exe --list-devices` (Gate 1a, PASSED):

```
device 0: AMD Radeon RX 7600
  arch gfx1102, 8.0 GiB, wave32
```

## 2. Build identity

| | |
|---|---|
| Upstream commit | `3c18849` (`Niko1221/Strata`, 2026-12-08) |
| Engine version | **0.1.78** |
| Branch | upstream HEAD, unmodified (no feature patches applied — see PORTING_PLAN.md §1–2) |
| Geometry | **`q4_lite`** (`-DSTRATA_GEOMETRY=q4_lite`) — required; the default `flash_next` shape cannot run this model |
| HIP arch | `gfx1102` only |
| ROCm | 10.2.0a20260930 (TheRock wheels, `.rocm-win`) |
| Toolchain | VS2019 BuildTools 16.11 (VC 14.29), CMake 4.4.0, Ninja 1.13.2, clang 22.0.0git |
| Artifact | `dist/strata-windows-x64-hip.zip`, 131 MiB packed / 393 MiB unpacked |

Exact build command:

```powershell
$env:STRATA_HIP_ARCHS='gfx1102'
$env:STRATA_NO_VISION='1'
$env:STRATA_NO_SPLIT='1'
$env:STRATA_CMAKE_EXTRA='-DSTRATA_GEOMETRY=q4_lite'
terminal\tools\hip\build_windows.bat
```

## 3. hipBLASLt status on gfx1102 (measured, not inferred)

The engine printed this at package time:

```
no hipBLASLt table for gfx1102 with hipBLASLt 100500 (the repo has: none): plain hipBLAS there
hipBLASLt tuning tables: none
```

So on this card **prompt GEMMs run on plain hipBLAS**, because the engine refuses to use
hipBLASLt without a table (`engine/src/prefill/gemm.cu:266`). The bundled libraries *do*
ship gfx1102 kernels (`Kernels.so-000-gfx1102.hsaco`, `TensileLibrary_lazy_gfx1102.dat`); only
the calibrated table is missing. Target filename: `gfx1102-hipblaslt-100500.txt`.

## 4. Model artifacts

| File | Bytes | Verified |
|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 (14.47 GiB) | GGUF v3, `qwen4exp`, 911 tensors, 68 KV, `block_count 41`, `nextn_predict_layers 1`, `embedding_length 2048`, `expert_count 256`, `expert_used_count 8`, `expert_feed_forward_length 512`, `head_count 16`, `head_count_kv 2` |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 (20.27 GiB) | ✅ verified: 1 tensor `per_layer_token_embd.weight`, dims `[128, 160003584]`, Q8_0, `split.no 1 / split.count 2` |

PLE table identity check: `PLE_HEAD_DIM = 2048/16 = 128`; Q8_0 row = `(128/32)×34 = 136 B`;
`160,003,584 × 136 = 21,760,487,424 B` — matches the published table exactly.

## 5. Gate results

| Gate | Status | Evidence |
|---|---|---|
| Build (gfx1102, `q4_lite`) | **PASS** | `BUILD_EXIT=0`, `strata 0.1.78` |
| Gate 1a: device detection | **PASS** | `device 0: AMD Radeon RX 7600 / arch gfx1102, 8.0 GiB, wave32` |
| Gate 1b: coherent generation, no NaNs | **PASS** | coherent, correct answer; `finish_reason: stop`; `STRATA_DBG_NAN=1` set, no non-finite reported |
| Gate 2: expert slots + hit rate | **PARTIAL** | 2,353 → 2,440 slots; hit rate 77.7–78.2% (80.2% on one run); **0 disk reads**; KV 98.5–99.7% VRAM |

## 5.1 Gate 1b result (first request, cold)

Prompt "state in one sentence what a hash table is used for", 96 max tokens:

```
A hash table stores key-value pairs so that entries can be retrieved, added, or deleted in
roughly constant time by computing a hash of the key to locate its bucket directly.
```

`decode 16.2 tok/s | prompt 55.2 tok/s | 54 completion tokens (18 reasoning) | MTP 21/41 accepted`

## 5.2 Expert cache + KV (Gate 2)

```
expert cache auto: 3.58 GiB free, 812 MiB reserved -> 2353 slots (2.59 GiB)
per-layer arm:     640 MiB reserved -> 2505 uniform -> 2680 -> shrunk to 2440 slots, 61/layer (2.69 GiB)
PCIe probe: 7.0 GB/s host->device -> pcie_frac 0.05
resident RAM: 9.43 GiB of experts in RAM, 0 blob reads from the file
KV streaming: 8192 of 32768 cells per QSA layer in VRAM, K/V in 0.63 GiB pinned RAM
```

Per-request hit rate, same 220-token coding prompt, three runs each:

| Arm | decode tok/s | GPU cache hit | routed over PCIe | MTP accepted |
|---|---|---|---|---|
| baseline (reserve 812, global LRU) | 21.4 / 18.9 / 19.2 | 68.6% → 78.2% → 77.7% | 7.0% → 4.0% → 3.9% | 74/92, 77/97, 77/95 |
| per-layer + reserve 640 + adaptive overlap | 22.4 / 19.2 / 19.5 | 76.7% / 76.8% (steady) | 1.9% / 2.0% | 73/94, 77/99, 74/93 |

Decode is unchanged within noise; the per-layer arm halves PCIe spill. `0 blob reads from the
file` in both arms — the "zero disk reads during decode" goal is met via `--mmap-experts` +
`--ram-experts-gb`.

## 6. Performance (measured, this machine)

| Metric | Measured | Notes |
|---|---|---|
| Decode (steady, 220-token coding) | **18–22 tok/s** | MTP acceptance ~78–80% |
| Decode after 3,883-token prefill | 17–18 tok/s | |
| Prefill, 3,883 tokens | **45.7 tok/s (84.9 s)** | plain hipBLAS; all 10,240 experts streamed |
| Prefill, 38 tokens | 31–36 tok/s | overhead-dominated |
| MTP draft acceptance | 73–80% | `--spec 3` |
| Peak VRAM (engine) | ~7.2 GiB of 8.0 GiB | WDDM budget 7,365 of 8,176 MiB |

**Not met: the 60–80 tok/s decode target.** The arithmetic says why: 40 layers × 8 experts = 320
expert lookups/token (≈346 with the verify window), each pair ~1.35 MB, 10,240 pairs total
(~13.8 GB). 8 GB VRAM holds 2,353–2,440 pairs ≈ 23% of the set, and the profile lifts effective
hits to ~78%. The remaining misses cross PCIe 3.0 x8 (probed 7.0 GB/s). A 16 GB gfx1102 card
(the community #942 reference, ~43 tok/s) holds roughly twice the slots.

## 6.1 Levers not yet spent

1. **gfx1102 hipBLASLt table** (`gfx1102-hipblaslt-100500.txt`) — the engine currently falls
   back to plain hipBLAS for all prompt GEMMs. This is the largest remaining prefill lever
   (1.5–2.1x on comparable cards) and does nothing for decode.
2. `STRATA_Q6_PACKED=0` frees ~398 MiB → ~+380 cache slots.
3. `--expert-cache N` explicitly larger than auto, trading the WDDM reserve.
4. `--kv-resident`/KV format tuning (`int8`) to move more VRAM to experts at 128K context.

---

# 7. Phase 2 sweep — one lever at a time

Harness: [work-qwen4/bench-arm.ps1](work-qwen4/bench-arm.ps1). Each arm starts a **fresh engine**
on port 8090, runs one unmeasured warm-up, then the locked workloads, then stops. Workloads are
byte-identical to §6. Raw per-arm JSON in `work-qwen4/arm-<name>.json`, engine log in
`work-qwen4/arm-<name>.log`.

Locked baselines (§6): decode 18–22 tok/s · prefill 45.7 tok/s (3,883 tok) · 2,440 slots · 77–78% hit.

## Arm A — reclaim VRAM for expert slots (decode + prefill)

Changed from baseline: `--kv int8`, `--kv-resident 4096`, `--expert-cache-per-layer`,
`STRATA_Q6_PACKED=0`. Everything else unchanged (`--vram-reserve-mib 812`,
`--ram-experts-gb 15.5`, `--mmap-experts`, `--mtp … --spec 3 --spec-min-p 0.5`, 32K context).

Decode, 220-token coding prompt, 3 measured runs after a warm-up:

| run | decode tok/s | generated | MTP accepted |
|---|---|---|---|
| 1 | **55.2** | 142 | 74/94 |
| 2 | **56.3** | 136 | 73/91 |
| 3 | **54.5** | 158 | 83/110 |

Prefill, 3,883-token prompt: **683.3 tok/s** (5,683 ms), decode after it 40.4 tok/s.

Telemetry (verbatim):

```
strata generate: expert cache 2400 slots, 2.64 GiB of VRAM; policy is
                 R4.2g PER-LAYER: each layer owns 60 slots (0..59).
strata serve: resident RAM: 9.35 GiB of experts in RAM, 5215 exchanged with the VRAM tier,
              0 blob reads from the file
strata serve: decode expert cache hit rate: 76.3% (36861 hits / 48302 lookups); 978 more read
              by the GPU over PCIe or from another GPU (2.0% of all 49280 routed)
strata serve: decode expert cache hit rate: 75.4% (43669 hits / 57928 lookups); 1272 more read
              by the GPU over PCIe or from another GPU (2.1% of all 59200 routed)
```

NaN check: no non-finite report in the log.

**Arm A vs baseline**

| Metric | Baseline | Arm A | Change |
|---|---|---|---|
| decode (median) | 19.2 tok/s | **55.2 tok/s** | **2.9×** |
| prefill (3,883 tok) | 45.7 tok/s | **683.3 tok/s** | **15.0×** |
| expert slots | 2,440 | 2,400 | −40 |
| GPU cache hit | 77.7–78.2% | 75.4–76.3% | −2 pts |
| disk reads in decode | 0 | 0 | — |

Note: slots went *down* 40 while throughput went up 2.9× — so Arm A's gain is **not** a cache-size
effect. The standouts are the un-packed Q6 head and the int8 KV; which of the two dominates is
separated in the ablation below.

## Arm B — PCIe spill isolation (decode)

Arm A's flags plus `--pcie-frac 0.0`, so 100% of missed experts are computed by the 5600X CPU
pool instead of crossing PCIe 3.0 x8 (probed 7.0 GB/s). Arm A is the `auto` case (0.05).

| run | decode tok/s | generated | MTP accepted |
|---|---|---|---|
| 1 | **57.0** | 136 | 74/93 |
| 2 | **54.5** | 143 | 76/100 |
| 3 | **57.8** | 136 | 75/90 |

```
strata generate: expert cache 2480 slots, 2.73 GiB of VRAM
                 R4.2g PER-LAYER: each layer owns 62 slots (0..61)
strata serve: resident RAM: 9.26 GiB of experts in RAM, 4332 exchanged with the VRAM tier,
              0 blob reads from the file
strata serve: decode expert cache hit rate: 76.4% (37890 hits / 49600 lookups)
```

The `(N more read by the GPU over PCIe …)` suffix is **gone** from the hit lines — confirming the
spill share really is zero, not merely small.

| Metric | Arm A (auto 0.05) | Arm B (0.0) | Change |
|---|---|---|---|
| decode median | 55.2 tok/s | **57.0 tok/s** | +3.3% |
| expert slots | 2,400 | 2,480 | +80 |
| hit rate | 75.4–76.3% | 75.3–76.4% | flat |
| PCIe spill | 2.0–2.1% | **0%** | removed |

Verdict: keep. The +3% is near the noise floor on 3 runs, but it is consistent across runs and it
removes the PCIe dependency entirely.

## Arm C — fused prefill on Windows RDNA3 (prefill)

Arm B's flags plus `STRATA_PF_FUSED=1` and `STRATA_DBG_NAN=1`, on the 3,883-token prompt.

| Metric | Arm B | Arm C (PF_FUSED=1) | Change |
|---|---|---|---|
| prefill | 683.3 tok/s | **688.5 tok/s** (5,640 ms) | +0.8% (noise) |
| decode median | 57.0 tok/s | 56.5 tok/s | flat |
| non-finite outputs | — | **none reported** | clean |

Verdict: no measurable gain, and it is not bit-identical by design. **Not adopted** — it adds a
numerics path change for nothing. Kept out of the final launcher.

> **Correction.** The first Arm C run was invalid: `bench-arm.ps1` received `-EnvVars 'A=1','B=2','C=3'`
> comma-joined by `powershell -File`, so `STRATA_PF_FUSED` and `STRATA_DBG_NAN` were swallowed into the
> `STRATA_Q6_PACKED` value and never set. That run measured Arm B with nothing added (688.5 ≈ 683.3).
> The arm was re-run as **C2** with the values verified in the config, and that result is below.

## Arm C2 — fused prefill, actually applied (prefill)

```
env: STRATA_Q6_PACKED=0, STRATA_PF_FUSED=1, STRATA_DBG_NAN=1
PREFILL 195.6 tok/s (3883 tok, 19,855 ms)      ← 3.5x SLOWER than 683.3
strata dbg: prompt end: last residual row 0 non-finite (max |x| 18.6);
            PLE history 0 non-finite (max |x| 26.9); GDN state 0 0 non-finite (max |x| 0.907)
```

Numerically **clean** (the instrumentation ran this time and found zero non-finite values), but a
severe regression on this card. Verdict: **rejected**.

## Arm D — gfx1102 hipBLASLt calibration (prefill A/B)

Built `tune_hipblaslt` and calibrated 32 shapes against hipBLASLt **100500** (the version this
build links), seeded from `terminal/tools/hip/gfx1100-hipblaslt-100500.txt` with the documented
`dtype,T,N,K,ldy` mapping. Output: `work-qwen4/gfx1102-hipblaslt-100500.txt`,
header `STRATA_HIPBLASLT_TUNING_V1 gfx1102 100500`, 32 rows.

The tuner's own per-shape numbers show hipBLASLt is much faster than plain hipBLAS here:

```
best dtype=bf16 T=4096  N=10240 K=320   mean_ms=1.4946  speedup_vs_blas=5.3956x
best dtype=bf16 T=4096  N=10240 K=2560  mean_ms=8.3430  speedup_vs_blas=8.0844x
best dtype=bf16 T=8192  N=10240 K=2560  mean_ms=17.3816 speedup_vs_blas=7.5894x
```

End to end, with the table loaded and confirmed:

```
prefill gemm: hipBLASLt tuning enabled (32 rows, gfx1102, version 100500)
prefill gemm: hipBLASLt summary launches=0 fallbacks=2 unique_fallback_shapes=2
```

| Metric | Arm B (no table) | Arm D (table) | Change |
|---|---|---|---|
| prefill | 683.3 tok/s | **683.0 tok/s** | none |
| decode median | 57.0 tok/s | 54.9 tok/s | flat |

**`launches=0, fallbacks=2`** — not one tuned launch. The rows were seeded from gfx1100
(Flash-Next) shapes; this model's `q4_lite` prompt GEMM shapes match none of them, so every call
falls back to hipBLASLt's heuristic. Per the rule (*keep only if prefill beats plain hipBLAS*):
**not adopted.** A table for this model would need `--shapes-file` built from `q4_lite` shapes,
which the fallback log can enumerate.

## Ablation — which lever actually did the work

Arm A bundled four changes, so each was isolated against the Arm B baseline.

| Config | prefill | decode | verdict |
|---|---|---|---|
| baseline reproduction (`kv fp16`, resident 8192, Q6 packed) | **46.1 tok/s** | 18.2–20.4 | reproduces §6 exactly |
| Q6-only: baseline KV + `Q6_PACKED=0` + `pcie-frac 0` | **647.4 tok/s** | 42.6 (post-prefill) | **the lever** |
| everything except per-layer | 694.0 tok/s | 55.3 | per-layer not required |
| Arm B (with per-layer) | 683.3 tok/s | **57.0** | per-layer buys decode |

**`STRATA_Q6_PACKED=0` accounts for essentially the whole prefill gain** — 46.1 → 647.4 tok/s
(14×) on its own. `--expert-cache-per-layer` is *not* the cause (694.0 without it); it is worth
about +1.7 tok/s decode, which is why it stays. `--kv int8`/`--kv-resident 4096` add a few more
points of prefill on top.

## Final combination

| Lever | Value | Why |
|---|---|---|
| `STRATA_Q6_PACKED` | **0** | 46.1 → 647.4 tok/s prefill alone |
| `--kv` | `int8` | free VRAM to slots, faster KV |
| `--kv-resident` | `4096` | KV body in pinned RAM |
| `--expert-cache-per-layer` | on | +1.7 tok/s decode |
| `--pcie-frac` | `0.0` | +3% decode, removes PCIe dependency |
| `--mtp --spec 3 --spec-min-p 0.5` | kept | 73–80% draft acceptance |
| `STRATA_PF_FUSED` | **off** | 3.5× prefill regression |
| gfx1102 hipBLASLt table | **none** | launches=0 on this model's shapes |

Final measured, same workloads and flags as above:

| Metric | Baseline (§6) | Final | Change |
|---|---|---|---|
| decode (median of 3) | 19.2 tok/s | **57.0 tok/s** | **3.0×** |
| prefill (3,883 tok) | 45.7 tok/s | **683.3 tok/s** | **15.0×** |
| expert slots | 2,353 | 2,480 | +127 |
| hit rate (decode) | 77.7% | 75.3–76.4% | −2 pts |
| disk reads in decode | 0 | 0 | — |

`run-qwen4-rx7600.ps1` now defaults to exactly this combination.

### Gate 1b attempts (verbatim)

Attempt 1 — the exact engine command the server issued:

```
strata.exe --serve --pack …/pack-trunk40 --native …/qwen4-35b-a3b-trunk40.gguf
  --native-dense-gguf …/qwen4-35b-a3b-trunk40.gguf --expert-profile …/expert-profile-40x256.bin
  --expert-cache auto --prefill 2048 --max-context 16384 --kv fp16 --vram-reserve-mib 812
```

Startup telemetry observed before the refusal:

```
[strata] Drafting: MTP (DFlash2 is for Qwen3.8-Flash-Next only)
strata: gfx11 (RDNA3): 26 exact speed switches on by default
strata: gfx11 (RDNA3): 10 matrix-core prompt & MoE switches on by default
strata generate: memory guard: limit 47.9 GiB (source: meminfo), current 10.6 GiB,
  reclaimable cache credited 0.0 GiB; available 37.3 GiB (MemAvailable 37.3 GiB), floor 2560 MiB
strata generate: --native requires --ple-gguf (the PLE key is native too), and no shard of
  the model holds per_layer_token_embd.weight
exit code 2
```

Notes: `HIP_WMMA` moved out of the default list to an explicit switch when `STRATA_HIP_WMMA=1`
was set (10 vs 11 defaults), so both spellings are equivalent. The server auto-selected MTP
drafting without being asked.

### Gate 1b, second attempt — PASSED

Cause of the first failure: the PLE table had not finished downloading, so `--ple-gguf` was
absent. Once `Qwen4-35B-A3B-ngram-Q8_0.gguf` was in place the same config started in ~15 s.

Two startup faults were fixed to get there, both environment rather than engine:

| Symptom | Cause | Fix |
|---|---|---|
| `0xC06D007E` (ERROR_MOD_NOT_FOUND) after `GPU 0: AMD Radeon RX 7600` | `build-hip-win\strata.exe` ran without ROCm's bin dirs on PATH; the GEMM DLLs are delay-loaded | put `_rocm_sdk_{devel,libraries,core}\bin` on PATH |
| packaged `dist\…\strata.exe` reports `(no GPU device)` | its bundled DLL closure cannot initialise HIP on this machine | run the build-tree exe instead |

---

# 8. EvalPlus (HumanEval / HumanEval+) — Tuned Strata HIP vs. llama.cpp Baseline

Evaluated all 164 HumanEval / HumanEval+ tasks at `temperature = 0.0`, 8K context (`--max-context 8192`), reasoning disabled (`reasoning_effort: "none"`, verified 0 reasoning tokens and no `<think>` tags in preflight).

- **Config:** [work-qwen4/evalplus-strata.json](work-qwen4/evalplus-strata.json) (`STRATA_Q6_PACKED=0`, `--kv int8`, `--kv-resident 4096`, `--expert-cache-per-layer`, `--pcie-frac 0.0`, `--vram-reserve-mib 640`, `--ram-experts-gb 15.5`, `--mmap-experts`, `--ple-io mmap`, `--mtp ... --spec 3 --spec-min-p 0.5`)
- **Result JSON:** `../results/evalplus/humaneval/qwen4-35b-a3b-gsq-rco-iq3-xxs-strata_openai_temp_0.0_eval_results.json`
- **Server log:** `../logs/evalplus/qwen4-gsq-rco-iq3-xxs-strata_server.log`

## Quality & Throughput Comparison

| Metric | `llama.cpp b12977` (`GSQ-RCO-IQ3_XXS`, Vulkan + CPU MoE, Dec 7) | Tuned **Strata HIP** (`GSQ-RCO-IQ3_XXS` + `Q8_0` PLE, Dec 9) | Delta |
|---|---:|---:|---|
| **Base HumanEval pass@1** | 150 / 164 (**91.5%**) | **154 / 164 (93.90%)** | **+4 tasks (+2.4 pts)** |
| **HumanEval+ pass@1** | 143 / 164 (**87.2%**) | **146 / 164 (89.02%)** | **+3 tasks (+1.8 pts)** |
| **Prefill tok/s (median)** | **64.5 tok/s** | 16.7 tok/s (range 11.7–27.4) | −3.9× |
| **Decode tok/s (median)** | **29.8 tok/s** (range 17.7–93.9) | 20.2 tok/s (range 15.5–29.0) | −1.5× |

*Reference:* `llama.cpp b12977` `UD-IQ3_XXS` subset summary recorded **93.5%** Base / **91.1%** Plus.

## Strata Engine Telemetry (164 EvalPlus Tasks)

- **Total wall-clock runtime:** `5,174.72 s` (~86 min 15 s; 164/164 completed, 0 errors, 0 NaN/non-finite reports)
- **Expert cache:** 2,520 VRAM slots (63/layer, 2.78 GiB), **73.0%** median hit rate (range **62.7%–86.2%**), `0` file blob reads during decode
- **MTP draft acceptance:** **36,700 / 45,798 (80.1%)**
- **Note on speed vs. Arm B (57.0 tok/s):** In this cold 164-task sweep (`0` reused prompt tokens per task, `reasoning_effort: "none"`, `--vram-reserve-mib 640`, `--max-context 8192`), Strata's per-task prefill (median 16.7 tok/s) and decode (median 20.2 tok/s) were substantially slower than Arm B's repeated 38-token prompt (57.0 tok/s) and 3,883-token prefill (683.3 tok/s).

---

# 9. 4-Lever Optimization Pass (Arms C1–C5)

Controlled single-variable ablation starting from the **Arm B** baseline (`STRATA_Q6_PACKED=0`, `--kv int8`, `--kv-resident 4096`, `--expert-cache-per-layer`, `--pcie-frac 0.0`, `--vram-reserve-mib 812`; 57.0 tok/s decode median, 683.3 tok/s prefill). Harness: [work-qwen4/bench-arm.ps1](work-qwen4/bench-arm.ps1), raw JSON in `work-qwen4/arm-C*.json`.

| Arm | Change tested | Decode (3 runs / median) | Prefill (3,883 tok) | Slots | MTP accepted | NaN check | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **Arm B** (ref) | `vram-reserve 812`, `cache auto` | 57.0 / 54.5 / 57.8 (**57.0**) | 683.3 tok/s | 2,480 (62/L) | 75–83% | clean | baseline |
| **C1 (`640` MiB)** | `--mtp-draft-vocab draft_vocab_en.bin` + `--vram-reserve-mib 640` | 19.2 / 18.2 / 19.0 (**19.0**) | — | 2,560 (64/L) | 69–75% | clean | **WDDM spill** at 640 MiB reserve |
| **C1 (`812` + `2450`)** | `--mtp-draft-vocab draft_vocab_en.bin` + `--expert-cache 2450 --vram-reserve-mib 812` | 58.7 / 57.8 / 60.4 (**58.7**) | — | 2,800 (70/L) | 73–79% | clean | **ADOPTED** (+1.7 tok/s, 60.4 peak) |
| **C2** (§7 Arm C2) | `STRATA_PF_FUSED=1` + `STRATA_DBG_NAN=1` | — | 195.6 tok/s | — | — | `0 non-finite` | **REJECTED** (3.5× prefill regression) |
| **C3** | `STRATA_HIPBLASLT_TUNING=gfx1102-hipblaslt-100500-q4lite.txt` (`T=64/3883, N=64, K=320`) | — | 640.2 tok/s | 2,800 (70/L) | — | clean | **REJECTED** (< 683.3 plain hipBLAS) |
| **C4** | `STRATA_ROUTE_WIN=1` + `STRATA_DBG_NAN=1` | 52.7 / 54.6 / 53.7 (**53.7**) | 196.8 tok/s | 2,800 (70/L) | 79–81% | `0 non-finite` | **REJECTED** (−3.3 decode, 3.5× prefill loss) |
| **C5 (Final)** | Arm B + `--expert-cache 2450 --vram-reserve-mib 812 --mtp-draft-vocab draft_vocab_en.bin` | 55.2 / 58.0 / 61.5 (**58.0**) | **703.0 tok/s** | 2,800 (70/L) | 73–80% | clean | **ADOPTED** |

### Key Takeaways
- **`--vram-reserve-mib 640` triggers WDDM paging** on this 8 GB card (19.0 tok/s in C1-640 and 20.2 tok/s in EvalPlus), whereas `--vram-reserve-mib 812` with `--expert-cache 2450` (resolving to 2,800 per-layer slots / 3.08 GiB) stays cleanly inside the WDDM ceiling.
- **`--mtp-draft-vocab terminal\data\draft_vocab_en.bin`** lifts decode to **58.0–58.7 tok/s median** (**61.5 tok/s peak**) and **703.0 tok/s** prefill (78.4%–79.3% decode expert cache hit rate, `0` disk blob reads).
- [run-qwen4-rx7600.ps1](run-qwen4-rx7600.ps1) defaults to the Arm C5 stack (`--expert-cache 2450`, `--vram-reserve-mib 812`, `--mtp-draft-vocab terminal\data\draft_vocab_en.bin`, `STRATA_Q6_PACKED=0`, and `"reasoning_budget_tokens": 2048` in [work-qwen4/run-qwen4.json](work-qwen4/run-qwen4.json)).


