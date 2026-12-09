# PORTING_PLAN — RX 7600 8 GB (gfx1102), Qwen4-35B-A3B

**Status:** Phase 2 complete. **The brief's premise is falsified by the code** — there is
almost nothing to port. This document records the evidence and the revised plan.

- Upstream base: `Niko1221/Strata` @ `3c18849` (2026-12-08), cloned to `./strata-rx7600`
- Reference forks: `_ref/qwen4-35b-flash2` (merge-base `ac85058`, 48 commits ahead),
  `_ref/strata-qwen4` (12 files, patch-only repo)
- Target: RX 7600 8 GB, gfx1102, RDNA3, PCIe 3.0 x8, Ryzen 5 5600X, 47.9 GB RAM

---

## 1. Finding: the four "port from flash2" features already exist upstream

Every flag the brief asked us to port is parsed at upstream `HEAD`, with the semantics the
brief describes. They are *not* fork features; `flash2` merely passes values for them.

| Flag | Upstream parse site | Default | Unit | Note |
|---|---|---|---|---|
| `--expert-cache-per-layer` | `engine/src/program/generate.cpp:4442` | `false` (`:939`) | bool | help text at `:1502`; auto-enabled for heterogeneous native packs (`:10024`) |
| `--kv-resident N` | `engine/src/program/generate.cpp:4112` | `0` = all KV in VRAM (`:850`) | **cells per QSA layer** (not tokens) | min 4096 (`engine/src/core/layer.cpp:763`); env `STRATA_KV_RESIDENT_MIN` |
| `--ram-experts-gb F` | `engine/src/program/generate.cpp:4480` | `0` = off (`:916`) | **GiB** (`:4489`) | env `STRATA_RESIDENT_PIN`, `STRATA_RESIDENT_HEADROOM_GIB` (default 4) |
| `--vram-reserve-mib N` | `engine/src/program/generate.cpp:4202` | **700 MiB** (`:987`) | MiB | WDDM floor logic `low_vram_rules.hpp:41-44`: ≥6 GiB card → 640 MiB floor, HIP-on-Windows auto-cache floor 2560 MiB (`:9921`) |

Windows quirks named in the brief are also upstream and predate the fork:

- `STRATA_WDDM_BUDGET` — `engine/src/core/device.cu:191-218` (DXGI `QueryVideoMemoryInfo`).
- `STRATA_STACK_ISOLATE` — `engine/src/program/generate.cpp:27465-27482`, default **on**.
- `STRATA_HIP_WMMA=1` — `docs/AMD_HIP.md` integrated-GPU switch set (opt-in on discrete cards).

### 1.1 The flash2 fork's entire engine delta

`git diff --stat 3c18849...HEAD -- engine/ terminal/` (three-dot, against upstream **HEAD**)
= **3 files, 9 insertions**:

| File | Change | Portable? |
|---|---|---|
| `engine/src/kernels/cuda/iq_kernels.cu` | adds IQ2_XXS/IQ2_XS ids `16,17,22,29` to `STRATA_D_FMTS` | **No** — CUDA-only, and upstream `:968` already has `16 17 18 19 20 21 22 23 29` (a superset). Irrelevant to IQ3_XXS. |
| `terminal/serve/server.py` | log string → "GPU expert cache …% hit" | Cosmetic |
| `terminal/serve/prometheus.py` | metric help text | Cosmetic |

The other 45 of 48 commits are docs, launch JSON/`.bat`, a personal `llmchat/` app, and
Windows packaging. **Verdict: zero backend-agnostic engine features in flash2 are absent
from upstream HEAD.** Patch B and Patch C of the brief are already shipped.

> Four flags in the fork's extra config (`llmserver-qwen4-poly-iq4.json`) do *not* exist in
> either tree — `--ram-experts-mib`, `--vram-pool`, `--stage-ring`, `--expert-swaps`. They
> belong to a third-party `strata-poly-p11.exe`. Upstream rejects unknown flags
> (`generate.cpp:4507`). Do not adopt them.

### 1.2 The strata-qwen4 patch is also unnecessary

`patches/0001-qwen4-engine.patch` (960 lines, 12 files) — audited hunk by hunk against
upstream HEAD: **zero hunks are required.**

- Already present: `family_layout.hpp` (`nextn_predict_layers`, `n_mtp_layers`),
  `q4_lite.hpp` (`n_mtp_layers = 1`), `gguf_reader.hpp:916-977` (MTP tail, `compress_ratios`),
  `strata_tokenizer.py:102-185` (`qwen4` → QWEN35 pre-tokenizer, `ignore_merges`),
  `iq_pack.py:456-461` (MTP-block filtering), `rdna_gr.cu:8,31-36` (geometry constants, `LU`).
- Superseded by an opposing upstream strategy: the patch splits fused `attn_qkv_gate`
  inside the reader/`iq_pack`; upstream instead **refuses** merged GGUFs (`iq_pack.py:282-285`)
  and routes users to `qwen4_split_gguf.py`.
- Absent but optional: `STRATA_Q4_TRACE` NaN instrumentation (`mtp.hpp`, `mtp.cpp`,
  `generate.cpp`) and two perf knobs in `rdna_gr.cu` (`STRATA_RDNA_GR_UP_P`, `_RW`).
- `mtp_rt_qwen4.py` is a duplicate of the richer upstream `qwen4_mtp_rt.py`.

**Native Qwen4 MTP already works upstream** — via a conversion step, not GGUF-native names:

```
python terminal/tools/qwen4_mtp_rt.py --gguf <IQ3_XXS.gguf> --out mtp-rt-blk40 --experts native
# then: --mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5
```
Measured upstream (`docs/QWEN4_35B.md:379-401`, R9700 gfx1201, IQ3_XXS):
decode 88.6 → **148.8 tok/s** with `--spec 3`, **79% drafts accepted**, byte-identical text.
The GGUF-raw `nextn.hc_head_*` names are still unexecuted by the engine — the converter is
mandatory. `--spec 3` is Control's default for a Qwen4 GGUF with MTP. **Patch A is unnecessary.**

---

## 2. The one real, unshipped optimisation: a gfx1102 hipBLASLt tuning table

This is the only finding that maps to a genuine speed gain on this card.

- Bundled libraries **do** support gfx1102: `hipblaslt/Kernels.so-000-gfx1102.hsaco`,
  `rocblas/TensileLibrary_lazy_gfx1102.dat`.
- **No gfx1102 table ships.** `terminal/tools/hip/` holds tables for gfx1100, gfx1103, gfx1150,
  gfx1151, gfx1200, gfx1201 only — plus `gfx1030-rocblas-*`.
- Without a table the engine does **not** use hipBLASLt defaults — it abandons hipBLASLt:
  `engine/src/prefill/gemm.cu:266` — *"without a table the prompt GEMMs fall back to plain
  hipBLAS"*, and `create_hipblaslt_state()` returns `nullptr` when no table resolves, printing
  `using hipBLASEx`.

**So: on this card, today, prompt GEMMs run on plain hipBLAS.** That answers the brief's
hipBLASLt question and is the largest available prompt-side win.

Calibrate (a few minutes), then A/B it:

```powershell
cmake --build build-hip-win --target tune_hipblaslt
# seed rows from the shipped gfx1100 table (solution ids are arch-scoped, so they are only a shape template)
$cases = Get-Content terminal\tools\hip\gfx1100-hipblaslt-100200.txt | Select-Object -Skip 2 |
  ForEach-Object { $f = $_ -split '\s+'; " --case $($f[0]),$($f[4]),$($f[1]),$($f[2]),$($f[3])" }
& .\build-hip-win\tune_hipblaslt.exe $cases --tuning-out gfx1102-hipblaslt-<ver>.txt
python terminal\tools\hip\tune_hipblaslt.py 2>$null  # (if a wrapper exists; otherwise set the env var directly)
$env:STRATA_HIPBLASLT_TUNING = ".\gfx1102-hipblaslt-<ver>.txt"
```
Save as `terminal/tools/hip/gfx1102-hipblaslt-<hipblaslt-version>.txt`; `package_windows.py`
copies matching tables into the package `tuning/` folder. Verify with
`STRATA_HIPBLASLT_VERBOSE=1` — look for `fallbacks=0`.

Reference gains on comparable cards (`docs/AMD_HIP.md`): gfx1200 1.5–2.0x prompt speed;
gfx1103 90 → 187 tok/s (2.1x); gfx1151 community 2.11x.

---

## 3. Model inventory (corrected — earlier "truncated" claim was a unit error)

An earlier revision of this document claimed every local pack was truncated. **That was wrong**
and is retracted. The HF API reports sizes in decimal GB (`bytes/1e9`) while PowerShell's
`1GB` is GiB (`bytes/2^30`), and the two were compared directly. Normalised, every local file
matches HF byte-for-byte:

| Artefact | HF (decimal) | On disk | Verdict |
|---|---|---|---|
| `ISTA-DASLab/…GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15.54 GB | 15,537,914,144 B = **14.47 GiB** | **complete** |
| `unsloth/…UD-IQ3_XXS-00001-of-00002.gguf` | 17.21 GB | 16.03 GiB | **complete** |
| `unsloth/…UD-IQ3_XXS-00002-of-00002.gguf` | 11.52 GB | 10.73 GiB | **complete** |
| `…/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21.76 GB | **21,760,487,616 B = 20.27 GiB** | was missing; **now present and verified** |
| MTP head (`blk.40`) | in-file | in weights | no download needed |
| `mmproj-…-BF16.gguf` | 0.9 GB | absent | optional (vision only) |

Lesson applied: sizes are now compared in **bytes**, never across display units.

The ngram table was absent from every HF cache on this machine (the `ISTA-DASLab` cache held
only `refs/` + a `main` pointer, zero blobs). It has since been fetched to a **local** path,
`models/ngram-qwen4/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, and verified from its own header:
1 tensor `per_layer_token_embd.weight`, dims `[128, 160003584]`, Q8_0 — i.e. exactly the
`q4_lite` PLE table (`PLE_HEAD_DIM = 2048/16 = 128`).

**`G:` is a Google Drive volume** (`Mon Drive`, `.shortcut-targets-by-id`, `.Encrypted`), not
local storage — a 21.76 GB file there would be uploaded, and directory creation from a
detached process fails. Do not target it.

GGUF headers were read directly (no load) to validate the weights before use: `qwen4exp`,
`block_count 41`, `nextn_predict_layers 1`, `embedding_length 2048`, `expert_count 256`,
`expert_used_count 8`, `expert_feed_forward_length 512`, `head_count 16`, `head_count_kv 2`,
911 tensors, 68 KV pairs, GGUF v3.

### 3.1 Target choice is forced by RAM, not by size

| Pack | Weights | + ngram Q8_0 | Total resident | Fits 47.9 GB? |
|---|---|---|---|---|
| **GSQ-RCO IQ3_XXS** | 15.54 GB | 21.76 GB | **37.30 GB** | ✅ ~10.6 GB for Windows + KV |
| UD-IQ3_XXS | 28.73 GB | 21.76 GB | **50.49 GB** | ❌ exceeds physical RAM |

UD-IQ3_XXS cannot keep its experts RAM-resident beside the 21.76 GB table on 48 GB, which is
the whole point of the exercise — it would revert to disk reads during decode. **GSQ-RCO is
the only viable pack here**, which is also why ISTA-DASLab publishes it in that shape.

Layout used: weights at `models/Qwen4-35B-A3B-GSQ-RCO-GGUF-fresh/`, ngram at
`G:\qwen4-models\ngram\` (keeps ~22 GB free on `C:` for the ~12-15 GB build tree).

### 3.2 Model preparation (upstream toolchain, verified present)

GSQ-RCO ships llama.cpp's merged layout, so it needs the documented two-step conversion
before the engine will take it — `iq_pack.py:282-285` refuses merged `attn_qkv_gate`:

```powershell
# 1. trunk view: drops blk.40, splits attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject
python terminal\tools\qwen4_split_gguf.py `
  --gguf  ..\models\Qwen4-35B-A3B-GSQ-RCO-GGUF-fresh\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
  --out   qwen4-35b-a3b-trunk40.gguf

# 2. pack (byte-exact slices for quantized rows; no re-quantization)
python terminal\tools\iq_pack.py --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16

# 3. expert profile: uniform 40 x 256
python terminal\tools\make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile-40x256.bin

# 4. MTP drafter from the in-file blk.40
python terminal\tools\qwen4_mtp_rt.py --gguf qwen4-35b-a3b-trunk40.gguf --out mtp-rt-blk40 --experts native
```

`--ple-gguf` points at the **separate ngram file** (for GSQ-RCO the PLE table is not inside
the weights shard, unlike the Unsloth packs where it lives in shard 2).

### RAM budget caution
`21.76 GB` (ngram) + `15.54 GB` (experts) = **37.30 GB** of 47.9 GB. Windows + the engine +
pinned KV body must fit in the remaining ~10.6 GB. Therefore:
- let the ngram table be **mmap'd / page-cache** (reclaimable), not `mlock`ed — i.e. do not
  pin it, or `--ram-experts-gb` will OOM under the Windows commit limit;
- `--ram-experts-gb` belongs at **≈15.5**, not 16+;
- this is exactly the failure `flash2` hit (`486bb715d`: *"8 GiB RAM experts (Windows commit
  limit rejected 12)"*).

---

## 4. Revised plan

### 3.3 Build must be configured for the `q4_lite` geometry (blocking)

`build_windows.bat` does **not** pass `-DSTRATA_GEOMETRY`, so it builds the default
`flash_next` shape — which is **not** Qwen4-35B-A3B. `kCompiledGeometry` is compile-time
(`engine/include/strata/core/geometry.hpp:72`): kernels fix dimensions as `constexpr` and
assert them against the compiled shape. The runtime geometry is re-read from the GGUF
(`generate.cpp:6100`), but the kernels stay bound to whatever was compiled.

| Header | n_embd | layers | experts | n_ff | hc_lr | MTP layers |
|---|---|---|---|---|---|---|
| `flash_next` (build default) | ModelGeometry defaults (`n_ff_shexp` 640) | — | — | 640 | — | 0 |
| **`q4_lite`** | **2048** | **40** | **256** | **512** | **256** | **1** |

`docs/QWEN4_35B.md` builds with `-DSTRATA_GEOMETRY=q4_lite` for exactly this reason, and
Control ships a per-model engine for `GSQ-RCO-IQ3_XXS`. A `flash_next` binary would either
refuse the file or compute garbage.

**Applied fix:** `STRATA_CMAKE_EXTRA='-DSTRATA_GEOMETRY=q4_lite'` on `build_windows.bat`
(the script forwards it to the cmake configure line). Note the script skips reconfiguring when
`build-hip-win\build.ninja` already exists, so the build dir must be absent for a geometry
change to take effect.

### Phase 1 (mostly done)
- [x] Toolchain audit — git 2.43, CMake 4.4, Python 3.12.2, VS2019 BuildTools 16.11 (VC 14.29) present.
- [x] Ninja installed (`_bin\ninja.exe`, 1.13.2).
- [ ] **ROCm: not installed.** `build_windows.bat` wants TheRock wheels
      (`rocm[device-gfx1102]==10.2.0a20260930`, ~7 GB, nightly index) in `.rocm-win`.
      The local `runtime/hip-sdk` (HIP 7.2.53211) is *not* a `rocm-sdk` layout
      (`rocm-sdk.exe` absent) and cannot be reused by the script as-is.
- [ ] Model download (needs confirmation).
- [ ] Build gfx1102-only: `set STRATA_HIP_ARCHS=gfx1102` then `terminal\tools\hip\build_windows.bat`.
- [ ] **Gate 1:** `strata-device.exe --list-devices` shows gfx1102; smoke generation coherent, no NaNs.

### Phase 2 (done)
- [x] Diff analysis of both reference repos; `PORTING_PLAN.md` written.

### Phase 3 (revised — no feature patches)
- [ ] Patch A: **none.** Convert `blk.40` → `mtp-rt-blk40`, verify MTP drafting + no NaNs.
- [ ] Patch B: **none.** Use `--ram-experts-gb 15.5 --vram-reserve-mib 812`; verify 0 disk reads.
- [ ] Patch C: **none.** Use `--expert-cache-per-layer --kv-resident 8192`.
- [ ] **New work:** calibrate `gfx1102-hipblaslt-*.txt`; A/B prompt speed.
- [ ] Gate 2: expert-cache slot count and hit rate on a multi-turn coding prompt.

### Phase 4
- A/B benchmark matrix: MTP off/on × `STRATA_HIP_WMMA` 0/1 × table off/on, at 32K and 128K.
- `run-qwen4-rx7600.ps1` on 127.0.0.1:8080.

---

## 5. Realistic expectations (stated before measuring)

- Same-arch community reference: gfx1102 **RX 7600 XT 16 GB** (#942) ≈ **43 tok/s decode,
  250–300 tok/s prompt**, with 16 GB of VRAM. We have 8 GB.
- The brief's 60–80+ tok/s figure has a real precedent — `flash2`'s own artefact
  `docs/images/qwen4-35b-a3b-rtx4060-8gb-91tps.png` — but that is **CUDA on an RTX 4060**,
  not HIP/RDNA3.
- Decode on 8 GB is bound by expert-cache capacity and PCIe 3.0 x8 (~3.9 GB/s usable):
  every miss is a host→device copy. Expect the honest number to land between these, and
  let the `timings` object decide. No figure will be reported before it is measured.
