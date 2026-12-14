# VoltaXceed

**English** · [한국어](README.ko.md) · [**1,000+ tok/s Showcase**](docs/SHOWCASE_QWEN4_1000TOK_V100.md) · [**Optimal Setup Guide**](docs/OPTIMAL_SETUP_GUIDE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#scope--requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed is a standalone C++20/CUDA inference engine built specifically to run **`qwen4exp`-family MoE models** — **Qwen3.8-Flash-Next** (120B MoE) and **Qwen4-35B-A3B** (35B MoE) — at high speed on **1–6× NVIDIA Volta (`sm_70`) GPUs** (Tesla V100 16/32 GB, Titan V) with automatic 3-tier `VRAM ↔ Pinned RAM ↔ SSD` offloading, speculative decoding (`MTP` / `DFlash2` / `DMTP`), prompt-aware `--lang-guard`, and an OpenAI/Ollama-compatible HTTP server.

---

## Volta `sm_70` Showcase: `1,002.26 tok/s` Single-Stream · `3,050.51 tok/s` Unified `4+2` Multi-Request · `10,148.6 tok/s` `4K` Prefill on 2017 Tesla V100 (`Qwen4-35B-A3B-KO VTQ-5.1bpw`)

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

- **EN**: On `6× Tesla V100-SXM2-16GB` (`4× TP-EP-4` Target + `2×` 64-Slot Dual-GPU `DFlash2-B16`, `100% ALL-VRAM` experts) safe-unlocked via **[volta-doctor](https://github.com/wjsghk7664/volta-doctor)** (`ECC DBE = 0`), **`Qwen4-35B-A3B-KO` ([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ))** reaches **`1,002.26 tok/s`** single-stream (`C=1` Default `T=0.0`, `E[τ] = 11.59`, `3/3` consecutive reps `>1,001 tok/s`, `TTFT = 62.0 ms`), **`886.28 tok/s` EN Code / `872.72 tok/s` KO Structured** in **100% Strict Lossless mode (`--no-relax`, `invariance_mismatches = 0`)**, **`3,010.26 tok/s` at `C=32` and `3,050.51 tok/s` overlap (`2,646.36 tok/s` steady, `E[τ] = 392.17 tok/win`) at `C=48`** on a **single zero-restart Unified `4+2` server** *(companion `VTQ-4.2bpw` reaches `3,100.78 tok/s`)*, and **`10,148.6 tok/s` at `4K` (`0.404 s`) · `8,699.7 tok/s` at `16K` · `8,537.0 tok/s` at `32K`** in standalone `vx-prefill`.
- **KO**: **[volta-doctor](https://github.com/wjsghk7664/volta-doctor)** 무플래싱 안전 언락(`ECC DBE = 0` 검증)이 적용된 `6× Tesla V100-SXM2-16GB` (`4× TP-EP-4` 타깃 + `2×` 64슬롯 듀얼 GPU `DFlash2-B16`)에서 **`Qwen4-35B-A3B-KO` ([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ))** 단일 스트림(`C=1`) 기본 모드 **`1,002.26 tok/s`**(`E[τ] = 11.59`, 3회 연속 `>1,001 tok/s`) 및 **100% 엄격 무손실(`--no-relax`) `886.28 tok/s`(영문 코드) / `872.72 tok/s`(한국어 구조화)**, 단일 `4+2` 무재시작 통합 다중 요청 **`C=32` `3,010.26 tok/s` · `C=48` `3,050.51 tok/s` overlap (`2,646.36 tok/s` steady)** *(동반 `VTQ-4.2bpw` `3,100.78 tok/s`)*, 순수 `vx-prefill` **`4K` `10,148.6 tok/s` (`0.404 s`) · `16K` `8,699.7` · `32K` `8,537.0 tok/s`**를 달성했습니다. *(아래 본문 기준표는 오버클럭 없는 100% 순정 `877.5 MHz` 실측치만 별도 구분해 표기합니다.)*
- **Full EN/KO Tables, Hardware Disclosure & Step-by-Step Reproduction Recipe**: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)**

---

### Scope & Requirements
VoltaXceed is intentionally specialized rather than a general-purpose framework:
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **Platform**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (NVIDIA dropped `sm_70` in CUDA 13.x), and the **NVIDIA proprietary kernel driver `< R590`** (`nvidia-open` does not support Volta).
- **Models**: `Qwen3.8-Flash-Next` (`48L / 512E`) and `Qwen4-35B-A3B` (`40L / 512E` / `256E`) GGUF v2/v3 shards (`general.architecture == "qwen4exp"`), across 44 weight formats (`1.5–16 bpw`, including GGUF-native **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Volta Tensor Quant `VTQ_T2..T5`, calibration-free `FITQ-128`, custom `NL3`/`NL4`, and standard `llama.cpp`-compatible GGUF formats `IQ3_*`..`Q8_0`/`BF16`).
- **Verification & Reproducibility**: GitHub Actions runs host-only builds (`-DVX_CUDA=OFF`, `CTest 11/11`), ASan+UBSan sanitizers, and Volta `sm_70` CUDA 12.9 compile/smoke checks (`-DVX_WERROR=ON`). Physical V100 benchmarks and `vx gpu-kcheck` / `vx-prefill pf-kcheck` results below are directly measured on our local V100 servers using the committed prompt sets in [`benchmarks/prompts/`](benchmarks/prompts/README.md) (`SHA256SUMS.txt`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) to reproduce them on your own V100 hardware.

> **`v0.3.3` Highlights (All-6-Format `int8` Dual-Row AVX2 `FITQ` CPU Lane `19.1×–27.5×` + `Qwen4` Popularity + Offload `DFlash2`/`DMTP`, 100% Pure Stock `877.5 MHz`)**: Adds branchless 8-wide AVX2 rotated-activation CPU expert kernels for **all 6 `FITQ_T2..T5` formats** (`19.1×–27.5×` vs scalar, `50–55 us/64n` at `T=4`, `inv = 0`, ASan clean), empirical `assets/qwen4_popularity.txt`, zero-static-slot/mixed-quant `ws_carve`/`ws_lend`, single-stage `<= 18 GiB` `64 MB` cuBLAS scratch margin, batched `DFlash2` `ple_ahead_nodes` fix, and offload `DFlash2`/`DMTP` auto-tuning. On a single pure-stock `1× V100-16GB` card (`877.5 MHz`, `ECC DBE = 0`): **`Qwen4 4.2bpw` (`21.6 GB`)** surges **`+47.0%`** to **`361.9 tok/s`** (`T=0.7` **`349.7`**, `E[τ]=7.81`, `DFlash2` lossless; `KO Code` **`268.3`**, `DMTP-v4` lossless **`320.6`**, `Full-Accel` Code **`275.3`**); **`P6 FITQ-3.4bpw` (`55 GB`)** jumps **`+24%` to `+62%`** on default `slots=8` serving (`EN Code 49.1 → 79.7`, `KO Code 49.4 → 76.3`, `EN Struct 88.3 → 109.4 tok/s`, `CPU 47% || PCIe 53%`, TTFT `1.8×` faster) and reaches **`120.1 tok/s`** (`slots=1`, `KO Code 96.2` **`+22.2%`**), with **`P6 FITQ-3.7bpw` (`60.1 GB`)** at **`113.9 tok/s`** (`CPU 50% || PCIe 50%`). All `v0.3.2` multi-GPU NVLink & PCIe pure-stock baselines remain intact (`Qwen4 4+0 NVLink C=16` **`1,316.9 / 1,322.1 tok/s`**, `4+1 C=1` **`663.2`**, `P6 1+4 Hybrid 4.2bpw` **`390.8`**, `5.1bpw` **`327.2`** / `32K pf_hi` **`2,510.0 tok/s`**). See [docs/BENCHMARKS.md §1.5–1.6](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs) and [CHANGELOG.md](CHANGELOG.md).

---

## Pure Stock-Clock (`877.5 MHz`) Benchmarks Across V100 Topologies (`v0.3.2–v0.3.3`)

All numbers in both tables below are **directly measured on `VoltaXceed v0.3.2–v0.3.3` at 100% factory stock `877.5 MHz` HBM2 clock** (`ECC DBE = 0`, Best-of-3 excl. warmup on `sparkDash` EN + `sparkDash-KO` KO, `0` invariance mismatches). Separated historical `v0.1.7–v0.3.1` tables and optional non-stock `1,053 MHz` OC sweeps remain archived in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

> **Mode & Prefill Disclosure**: **Raw** is non-speculative (`--no-drafter`, `T=1`). **100% Lossless** uses `--no-relax` (exact target distribution at both `T=0.0` and `T=0.7`). **Full-Accel** uses default quality-gated greedy acceptance (`--relax 0.30, prose=0.10`, unshaped `T=0.0`, non-lossless) plus `--opt-in pf_hi`. **Pure Prefill** is measured via standalone `vx-prefill` (`def` exact `hi+lo` / `--opt-in pf_hi`, TTFT-separated).

### 1. Qwen3.8-Flash-Next (`120B MoE`, `FITQ` Headline + `NL3-CNY256`, Pure Stock `877.5 MHz`)

| V100 Topology (Stock `877.5 MHz`) | Model (`bpw`) & Mode | Raw (`T=1`) | **100% Lossless (`T=0.0` / `T=0.7`)** | **Full-Accel (`--relax 0.30`)** | 32K Pure Prefill (`def` / `--opt-in pf_hi`) | Multi-Req (`C=8` / `C=16`, overlap) |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (PCIe offload, `v0.3.3`) | `FITQ-3.4` / `3.7` (`VR` AVX2) | `51.1` | **`120.1`** / `114.6` (`Code 96.2`, `3.7`: `113.9`) | **`120.1`** (`Code 97.8`, `JSON 99.6`) | `874` / `1,152` | *(default `s8`: `109.4`, `+62%` Code)* |
| **`1×32 GB`** (PCIe offload) | `FITQ-3.4` / `3.7` (`VR`) | `48.8` / `48.6` | **`117.2`** / `114.5` · `114.7` / `112.3` | `117.0` / `114.2` | `920` / `1,184` · `928` / `1,191` | — |
| **`2×16 GB`** (Pure PCIe) | `FITQ-3.4` (`PP-2`) | `54.6` | **`193.8`** / `186.5` (`τ 3.81`) | `190.1` (`JSON 157.7`) | `1,457` / `1,898` | *(2× NVLink `NL3 C=8`: `282.1`)* |
| **`16+32 GB`** (Asym PCIe, Fix #6) | `FITQ-3.4` / `3.7` / `4.2` (`PP-2`) | `52.9` / `52.2` / `53.5` | **`182.7`** (`182.9`) / **`174.1`** / **`177.3`** (`177.6`) | **`182.7`** / **`176.8`** / **`180.4`** | `1,210/1,549` · `1,244/1,589` · `1,249/1,605` | — |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.4` (`PP-3`, `0` miss) | `70.9` | **`249.0`** / `238.9` (`KO 222.3`, `τ 6.07`) | `248.3` (`Code 200.6`) | `1,344` / `1,744` | **`C=8`: `375.2`** (`steady 341.9`) |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.7` (`PP-3`, `98.3%` VRAM) | `69.7` | **`183.7`** / `177.9` (`τ 5.80`) | `183.1` (`Code 154.1`) | `1,331` / `1,730` | `C=8`: `250.1` (`steady 230.8`) |
| **`4×16 GB NVLink`** (64 GB) | `FITQ-3.4` (`TP-4+EP-4`, `0` miss) | `114.4` | **`383.9`** / `363.4` (`τ 7.50`) | `381.8` (`Code 349.6`, `JSON 334.5`) | `1,968` / `2,916` (`4K 4,342`) | **`C=8`: `594.4`** (`steady 555.0`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-4.2`** (`0` miss, Flagship) | `104.5` | **`390.8`** / **`371.9`** (`s2 τ 10.20`; `s1 368.5`) | `390.5` (`JSON 320.7`, `Prose 247.4`) | **`2,468`** / **`3,419`** (`16K 3,653`) | **`C=16`: `519.4`** / **`540.8`** (`fa`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-5.1`** (`82.7 GB` Prefix-S3) | **`87.8`** (`+53%`) | **`327.2`** / **`299.3`** (`KO 322.7`, `+50%` vs `PP-5`) | **`328.2`** (`JSON 245.9`, `Prose 188.6`) | **`2,175`** / **`2,510`** (`4.79×` Fix #5) | **`C=16`: `379.2`** (`steady 351.1`) |
| **`4×16 GB NVLink`** *(Speed Ref)* | `NL3-CNY256` (`TP-4+EP-4`, `0` miss) | `114.4` | **`400.1`** / `377.1` (`τ 7.50`) | `396.9` (`Code 368.6`, `JSON 365.1`) | `2,277` / `3,348` (`4K 5,070`) | **`C=8`: `607.5`** (`steady 564.6`) |

*(PCIe `16+16+32 GB` sweet-spot note: `FITQ-3.4bpw` fits `13/13/22` with 100% static VRAM on all 3 cards -> `249.0 tok/s`, whereas `3.7bpw` puts `dev 2` at `98.3%` dynamic S3. Additional `NL3-CNY256` `v0.3.2` stock rows: `1×16G` `139.5`, `1×32G` `148.9`, `2×16G NVLink PP-2` `230.4`, `16+32G PCIe` `230.0`, `3×16G PP-3` `263.8 tok/s` — full breakdown in [docs/BENCHMARKS.md §1.5](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs).)*

---

### 2. Qwen4-35B-A3B (`35B MoE`, `FITQ 4.2bpw / 5.1bpw`, Pure Stock `877.5 MHz`)

| V100 Topology (Stock `877.5 MHz`) | Parallelism & Drafter | Raw (`4.2 / 5.1`) | **100% Lossless (`T=0.0` / `T=0.7`)** | **Full-Accel (`--relax 0.30`, `Code / JSON`)** | Pure Prefill `4K / 32K` (`--opt-in pf_hi`) | **`C=16` (`rows=128`, overlap · `%` of `N×900`)** |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (offload, `4.2bpw`, `v0.3.3`) | Single (`VR`, `DFlash2` / `DMTP` / `@emb`) | **`89.8`** | **`361.9`** / **`349.7`** (`τ 7.81`; `DMTP 320.6`; `@emb 259.0`) | **`354.4`** (`Code 275.3`, `KO JSON 249.6`) | `3,190` / `2,988` | *(+47.0% vs `v0.3.2`)* |
| **`1×32 GB`** (100% VRAM) | Single (`DFlash2 128K`) | `113.4` / `111.0` | **`379.3`** (`354.4`) / **`373.4`** (`357.4`) | `376.5` / `370.9` (`Code 350.6 / 333.7`) | `2,118/2,008` · `2,069/1,965` | **`523.0`** / **`539.5`** (`fa`, `189.2%`) |
| **`2×16 GB`** (Pure PCIe) | `PP-2` (`@emb`) | `121.9` / `119.4` | **`345.1`** (`326.5`) / **`317.2`** (`298.2`) | `314.4` (`5.1`, `Code 294.8`, `JSON 302.5`) | `2,271/3,368` · `2,219/3,292` | — |
| **`16+32 GB`** (Asym PCIe, `4.2`) | `PP-2` (`@emb`) | `117.2` | **`323.4`** / `305.0` (`τ 5.54`) | `320.5` (`Code 269.4`, `JSON 271.0`) | `2,204` / `2,863` | — |
| **`2×16 GB NVLink`** | **`TP-2+EP-2`** (`DFlash2`) | `148.6` / `146.4` | **`562.9`** (`521.4`) / **`551.6`** (`511.3`, `τ 7.97`) | `559.7` / `546.2` (`Code 530.2 / 497.0`) | `5,772/5,374` · `5,716/5,334` | **`1,077.5`** / **`1,102.5`** (`fa`, `193.3%`) |
| **`3×16 GB NVLink`** (Fix #2) | **Pure `EP-3`** (`DFlash2`) | `118.0` / `116.7` | **`439.3`** (`416.4`) / **`434.6`** (`412.4`) | `437.7` / `431.9` (`Code 408.1 / 393.5`) | `4,738/4,301` · `4,711/4,276` | **`961.1`** / **`995.2`** (`fa`, `116.3%`) |
| **`4+0 NVLink`** | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`659.2`** (`606.7`) / **`647.9`** (`595.1`, `τ 7.97`) | `658.2` / `643.4` (`Code 626.9 / 585.6`) | **`9,649/6,874`** · **`9,617/6,793`** | **`1,316.9 / 1,294.0`** (**`fa 1,322.1 / 1,307.2`**, **`115.9–119.2%`**) |
| **`4+1 NVLink`** (+ Aux V100) | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`663.2`** (`607.6`) / **`652.8`** (`598.2`, `τ 7.97`) | **`661.1`** / **`648.2`** (`Code 635.1 / 590.4`) | *(same `4×` target)* | *(4+0 Code `C=16`: **`1,209.8 / 1,225.1`**)* |

> **Quality & `DMTP-v4` / `3×` Notes**: `DMTP-v4` (`4+0` / `4+1` NVLink) reaches **`589.6 / 577.7 tok/s`** lossless (`EN Prose` **`326.1 / 309.3`**, `KO JSON Guided` **`324.9 / 339.4 tok/s`**). Because `Qwen4` has `16` attention heads (`16 % 3 != 0`), `3× NVLink --parallel tp_ep` runs **Pure `EP-3`** (replicated dense layers + sharded routed experts over NVLink P2P), sitting between `3× PP-3` (`388.7 tok/s`) and `2×`/`4×` full `TP+EP` across decode, `C=16`, and `4K/32K` prefill. All FITQ KL ladders (`n_pos = 2,017` Flash-Next & `4,946` Qwen4 vs `Q8_0`, 10,000-resample 95% CIs) are strictly monotonic (`FITQ-3.4bpw` has `1.84× [1.52×, 2.15×]` lower KL than `NL3-CNY256`); see [docs/BENCHMARKS.md §4](docs/BENCHMARKS.md#4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis).

---

## Optimal Real-World Setup Cheat-Sheet (`sm_70` V100)

Choosing the right codec (`VTQ` vs `FITQ`), parallelism (`TP-EP` vs `PP` vs Multi-Replica), and drafter for your exact V100 rig makes a **`1.3×–2.3×` difference** in real-world throughput:

| V100 Hardware | Best `Qwen4-35B-A3B` Pick | Best `Qwen3.8-Flash-Next` (`120B`) Pick | Key Topology & Parallelism Rule |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2)* | `qwen4-4.2bpw` (`FITQ-4.2` AVX2 offload, `361.9 tok/s`) or `qwen4-vtq-2.2bpw` (`0`-miss VRAM) | `flash-3.4bpw` (`FITQ-3.4` AVX2 offload, `120.1 tok/s`, `>= 96 GB` RAM) | Use **`FITQ`** (`AVX2 int8` CPU lane `||` PCIe) when cold experts stream from RAM; use **`VTQ`** when `100%` of experts fit in VRAM. |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`** (`128K` KV) or **`qwen4-vtq-5.1bpw`** | `flash-3.4bpw` (`FITQ-3.4` AVX2 offload) | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + co-resident `DFlash2-B16` (`--stages 0 --lang-guard auto`). |
| **`2× V100-16GB`** *(Pure PCIe **or** NVLink2)* | **`qwen4-vtq-5.1bpw`** (`--stages 0,1 --parallel tp_ep`) | `FITQ-2.2bpw` / `VTQ-2.2bpw` (`48 GB`: `16+32G`) or `flash-3.4bpw` (`PP-2` offload) | **Even on pure PCIe without NVLink**, run `Qwen4-35B` with **`--stages 0,1 --parallel tp_ep` + `DFlash2-B16`** (much faster than `PP-2`!). |
| **`4× V100-16GB`** *(64 GB NVLink2)* | **`qwen4-vtq-5.1bpw`** (`C=1`: `TP-EP-4`; `C=8+`: `--stages "0,1;2,3"`) | **`VTQ-3.4bpw`** or **`flash-3.4bpw`** (`55.0 GB` core, `0` miss, `TP-EP-4`) | Stay inside the **`100%` static VRAM cliff** (`3.4bpw` `0`-miss beats `3.7bpw` `98%`-VRAM by `+35%` on `64 GB`). |
| **`6× V100-16GB`** *(96 GB NVLink2)* | **`qwen4-vtq-5.1bpw`**: Unified **`4+2`** (`C=1` **`1,002.3 tok/s`** · `C=48` **`3,050.5 tok/s`**) | **`VTQ-5.1bpw`** or **`flash-5.1bpw`** (`82.7 GB` core, `100%` All-VRAM) | Run a single zero-restart `4+2` instance (`VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5 --slots 48 --rows 512`) across `C=1..48` *(alt `C=2..16`: `2× 3-GPU` `2,473.9 tok/s`)*. |

- **Full Copy-Paste Templates (`1×..6×` PCIe/NVLink), Acceptance/Temperature Recipes, NUMA Core Rules & `volta-doctor` Safe-Unlock Checklist**: **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## Quickstart

### 1. Build (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(No GPU? Build host-only with `-DVX_CUDA=OFF` to run `ctest`, `vx sim`, `vx inspect`, and `vx plan --cards ...`.)*

### 2. Pick a Companion Quantized Model
- **Qwen3.8-Flash-Next (`Hugging Face: karwin7664`, bundled `mtp.vxd`)**:
  - **Best 64 GB quality (no imatrix)**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`55.0 GB` core, `128K f16 KV` on `4× 16 GB`)
  - **Best 64 GB speed**: [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB` core)
  - **48 GB (`3× 16 GB` / `16+32 GB`)**: [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) (`37.4 GB`) or [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Qwen4-35B-A3B (`Hugging Face: karwin7664`, embedded official Dec 7 MTP `e45bb95` + community GGUFs)**:
  - **VTQ 1.0 Volta Tensor Quant (`2.2 → 5.1 bpw`, standalone encoder: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), and [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) (`vx pull qwen4-vtq-5.1bpw`).
  - **Flagship FITQ (`4× 16 GB` `128K f16 KV` / `1× 32 GB`)**: [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) (`21.86 GB` core `+ 11.52 GB` RAM PLE) or [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) (`17.16 GB` core)
  - **`1× 16 GB` Core-in-VRAM (`0` routed misses)**: [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) (`12.46 GB` core `+ 11.52 GB` RAM PLE, `23.98 GB` total)
  - **Full 8-Bit Standard GGUF & `4+1` Aux Drafters**: [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` core) and [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`, re-distilled on `FITQ-5.1bpw` `m=0.15` + official Dec 7 `e45bb95` MTP; legacy [DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) also archived); all 7 `FITQ` tiers (`2.2 → 5.1 bpw`) plus third-party GGUF drop-in details in [docs/MODELS.md](docs/MODELS.md).

### 3. Pull, Inspect, Chat, or Serve
```bash
# Pull a curated quantized model (resumable + SHA-256 verified) and inspect public VX_* env vars
./build-volta/vx pull --list
./build-volta/vx pull qwen4-4.5bpw --dir ./models/qwen4
./build-volta/vx env

# Check detected V100 GPUs and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx plan ./models/qwen4/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw-00001-of-00002.gguf --notice

# Interactive terminal chat (strict lossless greedy requires --temperature 0 --no-relax; --lang-guard auto for Qwen4 KO/EN)
./build-volta/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080 (with /metrics and streaming tool calls)
./build-volta/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## Documentation Map

| Document | Contents |
|---|---|
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `VTQ-5.1bpw` `1,002.26 tok/s` single-stream (`886.28` strict lossless), `3,050.51 tok/s` (`4.2bpw`: `3,100.78`) zero-restart Unified `4+2` multi-request, & `10,148.6 tok/s` `4K` prefill showcase + reproduction |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | Real-world V100 optimal combination guide (`1×–6×` PCIe & NVLink matrices, `VTQ` vs `FITQ`, `TP-EP-2` vs `PP-2`, `C=1` vs `C=16` Multi-Replica, sampling recipes & system tuning) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Pure stock `877.5 MHz` 9-topology & Strict-vs-Relax tables (Flash-Next & Qwen4), large-sample FITQ-128 KL with 95% CIs, separated `1,053 MHz` OC sweep, and reproduction commands |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | Committed `.tok` / `.json` benchmark prompt suites, `SHA256SUMS.txt`, and `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Complete Flash-Next (`karwin7664` HF) & Qwen4-35B-A3B model/drafter catalog (`FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `@embedded`, `mtp.vxd`, `DFlash2`, `DMTP`), 3-tier memory, and `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax acceptance rules, default-on vs opt-in lossy items with measured `sm_70` KL, and certified exact kernel coverage |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Full build instructions, CLI command reference, `--lang-guard`, HTTP loopback security, key flags, and supported public `VX_*` environment variables |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Internal engine design, 3-tier moving market, Volta `sm_70` kernel architecture, directory map, and candid codebase scale / modularization roadmap |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | Release history, security policy, and contributor guidelines |

## License
MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Companion models on Hugging Face follow each upstream model's license (with the full `LICENSE` text included in every repo): **Qwen4-35B-A3B** derivatives are released under **Apache-2.0**, and **Qwen3.8-Flash-Next** derivatives are released under the **Qwen Community License 1.0**.
