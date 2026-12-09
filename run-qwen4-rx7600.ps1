# run-qwen4-rx7600.ps1 — Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an 8 GB RX 7600 (gfx1102), Windows HIP.
#
# Serves an OpenAI-compatible API on http://127.0.0.1:<Port> (default 8080).
#
# Verified against: Strata 0.1.78 (upstream 3c18849), geometry q4_lite, ROCm 10.2.0a20260930.
#
# Everything this script passes was confirmed on the real engine. Three things are NOT optional
# and will fail the start if mistyped:
#   1. --ple-gguf     the engine refuses --native without it ("--native requires --ple-gguf");
#                     the PLE/n-gram table is a hard dependency, not a tuning knob.
#   2. --mmap-experts + --expert-profile, whenever --ram-experts-gb is given
#                     ("--resident-cpu-experts requires --mmap-experts and a static --expert-profile").
#   3. the build must be the q4_lite geometry  (strata.exe --geometry prints q4_lite).
#
# Default is the 8 GB shape: experts mmap'd into RAM (no disk reads during decode), KV mostly in
# host RAM, a WDDM reserve, and MTP drafting.

[CmdletBinding()]
param(
  [int]    $Port            = 8080,
  [int]    $Context         = 32768,    # the measured configuration; 128K is not yet benchmarked here
  [string] $Kv              = 'int8',   # fp16 | int8 | fp8 | k8v4 | q4_0  (int8 won the Phase 2 sweep)
  [int]    $KvResident      = 4096,     # cells per QSA layer kept in VRAM (0 = all in VRAM)
  [double] $RamExpertsGb    = 15.5,     # ~15.54 GB of routed experts pinned in 48 GB RAM
  [int]    $VramReserveMib  = 812,      # WDDM reserve: stops Windows paging the card
  [string] $PcieFrac        = '0.0',    # share of missed experts fetched over PCIe; 0.0 = CPU pool (won Arm B)
  [switch] $Q6Packed        = $false,   # STRATA_Q6_PACKED=1 packs the output head; OFF won Arm A
  [switch] $NoMtp,                      # disable the native Qwen4 MTP drafter
  [int]    $Spec            = 3,        # MTP draft length
  [string] $DraftVocab      = 'terminal\data\draft_vocab_en.bin', # English/code draft vocab subset (won Arm C1/C5)
  [string] $Cache           = '2450',   # expert cache slots (2450 | auto | N); 2450 keeps small-context runs inside WDDM ceiling
  [int]    $ReasoningBudgetTokens = 2048, # thinking budget in strata-<model>.json; pair with client max_tokens >= 8192
  [switch] $NoPerLayerCache,            # disable --expert-cache-per-layer (on by default: won Arm A)
  [int]    $Prefill         = 2048,
  [string] $PleIo           = 'mmap',   # direct | mmap | ram. `direct` measured ~15 MB/s here (engine warning);
                                        # `ram` would need another 20 GiB beside the experts, so mmap is the fit.
  [switch] $GFX11DefaultsOff,           # A/B arm: STRATA_GFX11_DEFAULTS=0 (26 + 10 RDNA3 switches off)
  [switch] $WmmaOff,                    # A/B arm: STRATA_HIP_WMMA=0 (already on by default on gfx11)
  [switch] $DryRun                      # print the config + command, start nothing
)

$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$Work = Join-Path $Repo 'work-qwen4'

# Use the build-tree engine and put ROCm's DLL directories on PATH.
# Measured on this machine: dist\strata-windows-x64-hip\strata-device.exe reports "(no GPU device)"
# — its bundled DLL closure cannot initialise HIP here — while build-hip-win\strata-device.exe
# detects "gfx1102, 8.0 GiB". The build-tree exe needs ROCm's bin dirs on PATH, because the GEMM
# DLLs (rocblas/hipblas/hipblaslt) are delay-loaded and their absence surfaces as
# 0xC06D007E = ERROR_MOD_NOT_FOUND rather than a clean error.
$Exe = Join-Path $Repo 'build-hip-win\strata.exe'

$RocmVenv = Join-Path $Repo '.rocm-win'
$rocmBins = @()
foreach ($pkg in '_rocm_sdk_devel', '_rocm_sdk_libraries', '_rocm_sdk_core') {
  $bin = Join-Path $RocmVenv "Lib\site-packages\$pkg\bin"
  if (Test-Path $bin) { $rocmBins += $bin }
}
if ($rocmBins.Count) {
  $env:PATH = (($rocmBins + @($env:PATH)) -join ';')
} else {
  Write-Host "warning: no ROCm bin dirs found under $RocmVenv; GEMM DLLs may not load" -ForegroundColor Yellow
}

# ---------------------------------------------------------------- preconditions
$problems = @()

if (-not (Test-Path $Exe)) { $problems += "engine not built: $Exe (run terminal\tools\hip\build_windows.bat with STRATA_CMAKE_EXTRA=-DSTRATA_GEOMETRY=q4_lite)" }

$Pack      = Join-Path $Work 'pack-trunk40'
$Native    = Join-Path $Work 'qwen4-35b-a3b-trunk40.gguf'
$Profile   = Join-Path $Work 'expert-profile-40x256.bin'
$MtpDir    = Join-Path $Work 'mtp-rt-blk40'
$Ngram     = Join-Path (Split-Path -Parent $Repo) 'models\ngram-qwen4\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf'

foreach ($p in @(
  @{ Path = $Pack;    What = 'pack (iq_pack.py)' },
  @{ Path = $Native;  What = 'trunk GGUF (qwen4_split_gguf.py)' },
  @{ Path = $Profile; What = 'expert profile (make_profile.py)' },
  @{ Path = $Ngram;   What = 'PLE/n-gram table (REQUIRED by --native)' }
)) {
  if (-not (Test-Path $p.Path)) { $problems += "missing $($p.What): $($p.Path)" }
}
if (-not $NoMtp -and -not (Test-Path $MtpDir)) { $problems += "missing MTP drafter: $MtpDir (qwen4_mtp_rt.py)" }

if ($problems.Count) {
  Write-Host "Cannot start:" -ForegroundColor Red
  $problems | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
  Write-Host ""
  Write-Host "Model preparation (once):" -ForegroundColor Yellow
  Write-Host "  python terminal\tools\qwen4_split_gguf.py --gguf <weights.gguf> --out work-qwen4\qwen4-35b-a3b-trunk40.gguf"
  Write-Host "  python terminal\tools\iq_pack.py --gguf work-qwen4\qwen4-35b-a3b-trunk40.gguf --out work-qwen4\pack-trunk40 --compat-bf16"
  Write-Host "  python terminal\tools\make_profile.py --no-base --n-layer 40 --n-expert 256 --out work-qwen4\expert-profile-40x256.bin"
  Write-Host "  python terminal\tools\qwen4_mtp_rt.py --gguf <weights.gguf> --out work-qwen4\mtp-rt-blk40 --experts native"
  exit 1
}

# ---------------------------------------------------------------- geometry guard
$geo = (& $Exe --geometry 2>&1 | Out-String).Trim()
if ($geo -ne 'q4_lite') {
  Write-Host "Engine geometry is '$geo', expected 'q4_lite'. This model cannot run on it." -ForegroundColor Red
  Write-Host "Rebuild with: `$env:STRATA_CMAKE_EXTRA='-DSTRATA_GEOMETRY=q4_lite'" -ForegroundColor Yellow
  exit 1
}

# ---------------------------------------------------------------- engine args
$engineArgs = @(
  '--pack',                    $Pack,
  '--native',                  $Native,
  '--native-dense-gguf',       $Native,
  '--ple-gguf',                $Ngram,
  '--ple-io',                  $PleIo,
  '--expert-profile',          $Profile,
  '--expert-cache',            $Cache,
  '--prefill',                 "$Prefill",
  '--max-context',             "$Context",
  '--kv',                      $Kv,
  '--vram-reserve-mib',        "$VramReserveMib",
  '--ram-experts-gb',          "$RamExpertsGb",
  '--mmap-experts'
)
if ($KvResident -gt 0)  { $engineArgs += @('--kv-resident', "$KvResident") }
if (-not $NoPerLayerCache) { $engineArgs += '--expert-cache-per-layer' }
if ($PcieFrac -ne 'auto')  { $engineArgs += @('--pcie-frac', "$PcieFrac") }
if (-not $NoMtp) {
  $engineArgs += @('--mtp', $MtpDir, '--spec', "$Spec", '--spec-min-p', '0.5')
  if ($DraftVocab) {
    $dvPath = if ([System.IO.Path]::IsPathRooted($DraftVocab)) { $DraftVocab } else { Join-Path $Repo $DraftVocab }
    if (Test-Path $dvPath) { $engineArgs += @('--mtp-draft-vocab', $dvPath) }
  }
}

$envMap = @{}
if (-not $Q6Packed)    { $envMap['STRATA_Q6_PACKED'] = '0' }
if ($GFX11DefaultsOff) { $envMap['STRATA_GFX11_DEFAULTS'] = '0' }
if ($WmmaOff)          { $envMap['STRATA_HIP_WMMA'] = '0' }

$cfg = [ordered]@{
  exe        = $Exe.Replace('\','/')
  args       = $engineArgs
  cwd        = $Repo.Replace('\','/')
  tokenizer  = (Join-Path $Pack 'tokenizer').Replace('\','/')
  model_name              = 'qwen4-35b-a3b-gsq-rco-iq3_xxs'
  reasoning_budget_tokens = $ReasoningBudgetTokens
  log                     = (Join-Path $Work 'serve.log').Replace('\','/')
  port       = $Port
  gpu        = 0
  env        = $envMap
}
$cfgPath = Join-Path $Work 'run-qwen4.json'
# Write UTF-8 WITHOUT a BOM: PowerShell 5.1's `Set-Content -Encoding UTF8` emits one, and a BOM
# makes the JSON unreadable to the server's parser.
$json = $cfg | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($cfgPath, $json, (New-Object System.Text.UTF8Encoding $false))

Write-Host "config: $cfgPath" -ForegroundColor DarkGray
$engineArgs -join ' ' | Write-Host -ForegroundColor DarkGray
if ($envMap.Count) { ($envMap.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ' | Write-Host -ForegroundColor DarkGray }

if ($DryRun) { exit 0 }

# ---------------------------------------------------------------- serve
Write-Host ""
Write-Host "Serving OpenAI-compatible API on http://127.0.0.1:$Port  (Ctrl+C to stop)" -ForegroundColor Green
Write-Host "  model: $($cfg['model_name']) | ctx $Context | kv $Kv | kv-resident $KvResident | ram-experts ${RamExpertsGb} GiB" -ForegroundColor Green
Write-Host "  first start reads ~15 GB of weights; expect a minute or two before it answers." -ForegroundColor DarkGray

& python (Join-Path $Repo 'terminal\serve\server.py') --engine strata --config $cfgPath --host 127.0.0.1 --port $Port
