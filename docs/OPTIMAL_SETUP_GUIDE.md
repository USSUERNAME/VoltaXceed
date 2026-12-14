# Real-World Optimal Inference Guide for NVIDIA Volta (`sm_70`)
# NVIDIA Volta (`sm_70`) 실사용 최적 추론 조합 가이드

> **Purpose / 문서 목적**: This guide distills our empirical measurements across `1×` to `6×` Tesla V100 (`16 GB` / `32 GB`, PCIe & NVLink2) rigs into practical, copy-paste-ready combinations of **quantization format (`VTQ` vs `FITQ` vs `NL3`), parallelism (`TP-EP` vs `PP` vs `Multi-Replica`), speculative drafter (`DFlash2` vs `DMTP-v4` vs `@embedded` MTP), acceptance/sampling mode, and system tuning**.  
> `1장`부터 `6장`까지의 Tesla V100(`16 GB` / `32 GB`, PCIe 및 NVLink2) 실기 검증을 바탕으로, **내 하드웨어와 작업 목적에 가장 빠르고 안정적인 양자화·병렬화·투기 드래프터·옵션 조합**을 한눈에 선택할 수 있도록 정리한 실전 가이드입니다.

---

## 1. Quick Decision Matrix by Hardware Topology / 보유 GPU 구성별 최적 조합 요약표

### 1.1 `Qwen4-35B-A3B` (`35B MoE`, `+ 11.52 GB` Host-RAM `PLE`)

| GPU Hardware / 하드웨어 구성 | Best Use Case / 목표 | Recommended Model (`vx pull`) | Optimal Parallelism & Drafter / 최적 병렬화·드래프터 | Key CLI Flags / 핵심 실행 옵션 |
| :--- | :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 32 GB` RAM)* | **Quality + Fast Offload** *(품질·속도 균형 주력)* | `VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw` (`qwen4-4.2bpw`, `20.5 GB` core) | Single-GPU `VR` (`AVX2 int8` FITQ CPU lane + `DFlash2` / `DMTP-v4`) | `--stages 0 --lang-guard auto` *(stock lossless `361.9 tok/s`)* |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 24 GB` RAM)* | **Zero-Miss Low Latency** *(0 오프로드 저지연)* | `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` (`qwen4-vtq-2.2bpw`, `~12.5 GB` core) | Single-GPU `100% Core-in-VRAM` (`@embedded` MTP or `DFlash2`) | `--stages 0 --lang-guard auto` |
| **`1× V100-32GB`** | **1-Card All-VRAM Flagship** *(단일 카드 무오프로드)* | **`VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw`** (`qwen4-vtq-4.5bpw`) or **`VTQ-5.1bpw`** | Single-GPU `100% All-VRAM` + co-resident `DFlash2` | `--stages 0 --ctx 32768 --lang-guard auto` *(`4.5bpw` fits up to `128K` KV)* |
| **`2× V100-16GB` (Pure PCIe, No NVLink)** | **2-Card PCIe Sweet Spot** *(PCIe 2장 최고 속도)* | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) or **`VTQ-4.5bpw`** | **`TP-EP-2` (`--parallel tp_ep`) + `DFlash2`** *(much faster than `PP-2`!)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`2× V100-16GB` (NVLink2)** | **2-Card NVLink Flagship** *(NVLink 2장 주력)* | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`TP-EP-2` (NVLink LL16) + `DFlash2`** *(`+25–33%` vs `FITQ-5.1`)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`3× V100-16GB`** *(PCIe or NVLink)* | **Single-User Peak (`C=1~4`)** *(2+1 드래프터 분리)* | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`2+1` Split**: `2× TP-EP-2` Target + **`1×` Dedicated `DFlash2`** (`GPU 2`) | `--stages 0,1 --parallel tp_ep` + `VX_DFLASH2_DEVICE=2` |
| **`4× V100-16GB` (NVLink2)** | **Single-User (`C=1~2`)** vs **Multi-User (`C=8~16`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | `C=1~2`: **`TP-EP-4` (`4+0`)** · `C=8~16`: **`2× TP-EP-2` Dual-Replica** or `TP-EP-4 --slots 16` | `C=1`: `--stages 0,1,2,3 --parallel tp_ep`<br>`C=8+`: `--stages "0,1;2,3" --parallel tp_ep --slots 8` |
| **`5× V100-16GB` (NVLink2)** | **Dedicated Aux Drafter (`4+1`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`4+1` Split**: `4× TP-EP-4` Target + **`1×` Dedicated `DFlash2` / `DMTP-v4`** | `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4` |
| **`6× V100-16GB` (NVLink2)** | **`C=1` `1,002.3 tok/s` + `C=48` `3,050.5 tok/s` Unified `4+2`** *(or `4.2bpw` `3,100.8 tok/s`)* | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) *(or `VTQ-4.2bpw`)* | **Unified `4+2` (Zero-Restart `C=1..48`)**: `4× TP-EP-4` + `2×` 64-Slot Dual `DFlash2-B16`<br>*(Alt `C=2~16`)*: `2× 3-GPU` Dual-Replica (`2× [TP-EP-2 + DFlash2]`) | **Unified `4+2`**: `--stages 0,1,2,3 --parallel tp_ep --slots 48 --rows 512 --max-save 64` + `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`<br>See [Showcase Recipe](SHOWCASE_QWEN4_1000TOK_V100.md) |

---

### 1.2 `Qwen3.8-Flash-Next` (`120B MoE`, `+ 28.80 GB` Host-RAM `PLE`)

| GPU Hardware / 하드웨어 구성 | Aggregate VRAM | Recommended Model (`vx pull`) | Optimal Parallelism & Memory Regime | Key Notes & Real-World Sweet Spot |
| :--- | ---: | :--- | :--- | :--- |
| **`1× V100-16GB` / `1× 32GB`** *(`>= 96 GB` RAM)* | `16–32 GB` | **`VX-P6-Uncensored-FITQ-3.4bpw`** (`flash-3.4bpw`, `55.0 GB` core) | Single-GPU `VR` (`AVX2 int8` FITQ CPU lane `||` PCIe, bundled `mtp.vxd`) | `FITQ` AVX2 CPU lane overlaps `~50:50` with PCIe (`120.1 tok/s` `slots=1`; `109.4 tok/s` default `slots=8`) |
| **`2× V100-16GB` / `16+32 GB`** *(`>= 96 GB` RAM)* | `32–48 GB` | **`VX-P6-Uncensored-FITQ-3.4bpw`** (`flash-3.4bpw`, offload) or **`VTQ-2.2bpw`** (`flash-vtq-2.2bpw`, `37.4 GB`, 48 GB all-VRAM) | `PP-2` (`--stages auto`, `mtp.vxd`) | On `48 GB` (`3×16G` / `16+32G`), `flash-vtq-2.2bpw` (`37.4 GB`) or `flash-nl3` / `NL3-XXS` (`46.5 GB`) runs `0`-miss All-VRAM |
| **`16+16+32 GB` (Pure PCIe)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`) or **`FITQ-3.4bpw`** (`55.0 GB` core) | **`PP-3` (`13/13/22` layer split, `0` expert misses)** | **Critical `64 GB` Cliff Rule**: `3.4bpw` fits `100%` static VRAM (`249.0 tok/s` stock), whereas `3.7bpw` (`60.1 GB`) spills into dynamic offload (`183.7 tok/s`)! |
| **`4× V100-16GB` (NVLink2)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`) or **`FITQ-3.4bpw`** (`55.0 GB`) | **`TP-EP-4` (`--stages 0,1,2,3 --parallel tp_ep`, `0` miss, `128K f16 KV`)** | `64 GB` NVLink flagship (`383.9+ tok/s` lossless stock on `FITQ-3.4`, even faster with `VTQ-3.4`) |
| **`5× V100-16GB` (NVLink2)** | **`80 GB`** | **`VX-P6-Uncensored-VTQ-4.2bpw`** (`flash-vtq-4.2bpw`) or **`FITQ-4.2bpw`** (`67.6 GB` core) | **`1+4 NVLink Hybrid` (`--stages auto`, `0` miss)** | `80 GB` quality/speed sweet spot (`390.8+ tok/s` lossless stock, `32K pf_hi 3,419+ tok/s`) |
| **`6× V100-16GB` / `3× V100-32GB`** | **`96 GB`** | **`VX-P6-Uncensored-VTQ-5.1bpw`** (`flash-vtq-5.1bpw`) or **`FITQ-5.1bpw`** (`82.7 GB` core) | **All-VRAM `96 GB` (`0` miss)** | Near-lossless `5.1 bpw` (`28.4 dB` SQNR, `KL_mean 0.0029` vs `Q8_0`) completely resident in V100 HBM2 |

---

## 2. Five Golden Rules We Learned on Real V100 Hardware / 실기 검증으로 확인된 5대 핵심 원칙

### Rule 1 — `VTQ 1.0` vs `FITQ-128`: Match the Codec to VRAM Residency (`양자화 포맷 선택 기준`)
- **When all routed experts fit in V100 VRAM (`V` regime, `1×32GB` or `2×–6×` GPUs)**: Always prefer **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** (`VTQ-2.2bpw .. 5.1bpw`).
  - *Why*: `VTQ 1.0` aligns `8×128` Quadpair blocks directly to Volta's physical `HMMA.884` (`mma.sync.aligned.m8n8k4`) Tensor Core fragment layout (`0-ULP` FP16 decode & prefill across all 6 `VTQ_T2..T5` tiers up to `R = 512`), eliminating software dequantization overhead. On identical `2× V100-16GB TP-2` hardware at `5.1 bpw`, `VTQ-5.1bpw` delivers **`+25%` to `+33%` higher decode & prefill throughput** than `FITQ-5.1bpw` at equal near-FP16 perplexity.
- **When cold experts must stream from Host RAM (`VR` regime on `1× V100-16GB` PCIe)**: Both **`FITQ-128`** and **`VTQ 1.0`** now execute through dedicated branchless 8-wide **AVX2 `int8` CPU expert lanes** (`FITQ_T2..T5` rotated-activation int8 + `VTQ_T2..T5` quadpair-codebook int8), letting host CPU cores compute ~50% of routed experts in parallel with PCIe streaming (`FITQ-4.2bpw` / `VTQ-4.2bpw` for Qwen4; `3.4bpw` for Flash-Next).

### Rule 2 — Even on Pure PCIe `2× V100-16GB`, Use `TP-EP-2` (`--parallel tp_ep`) Instead of `PP-2` for `Qwen4-35B` (`PCIe 2장에서도 PP 대신 TP-EP 권장`)
- **Why `PP` is slower when VRAM fits `Qwen4-35B` (`32 GB` total VRAM)**: Pipeline Parallelism (`PP-2`) splits layers sequentially (`GPU 0 -> GPU 1`), so only 1 GPU computes at a time for `C=1`, AND multi-layer `DFlash2` hidden-state tap extraction cannot span sequential PP stages (forcing fallback to 1-layer `@embedded` MTP with `E[τ] ≈ 3.5–5.5`).
- **Why `TP-EP-2` wins even without NVLink**: With `--stages 0,1 --parallel tp_ep`, both V100s compute simultaneously (`1.8–1.9×` aggregate HBM2 bandwidth via Host-L3 P2P AllReduce) **and** unlock full **`DFlash2` Block-16** speculative windows (`E[τ] ≈ 8–11+`). *(Optional PCIe wire tuning: `VX_TP_HOST_FP16=2` halves D2H host-bridge traffic while keeping FP32 accumulation.)*

### Rule 3 — Unified `4+2` (`C = 1` `1,002 tok/s` $\rightarrow$ `C = 48` `3,101 tok/s`, Zero-Restart) vs `2× 3-GPU` Dual-Replica (`단일 4+2 무재시작 서버 vs 듀얼 레플리카 선택`)
- **Unified `4+2` Zero-Restart Server (`4× V100 TP-EP-4 Target + 2× V100 Dual DFlash2-B16`)**:
  - When you want **one running server instance** that preserves **`C = 1` `934–1,002+ tok/s`** single-user responsiveness **and** scales seamlessly to **`3,050.5 tok/s` (`VTQ-5.1bpw`) / `3,100.8 tok/s` (`VTQ-4.2bpw`)** at **`C = 32..48`** (`--slots 48 --rows 512 --max-save 64`), keep all 6 GPUs in the unified **`4+2`** layout (`--stages 0,1,2,3 --parallel tp_ep` with `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`).
  - *How it scales without restarting*: At `C = 1`, `worker0 + worker2` run dual-GPU bonus-token lookahead; as concurrency rises (`C = 2..48`), the two drafter V100s automatically switch to **50/50 sharded parallel multi-slot `DFlash2-B16` pre-drafting (`24 + 24` slots)** while the 4 target V100s engage `1-pass 8-tokens-per-MMA` L2-resident Hyper-Connections, fence-free `128-CTA` 2-phase `RSAG` NVLink2 AllReduce, and `kMaxCells = 5,120` `VTQ-Direct` Tensor Core MoE kernels.
- **Alternative `2× 3-GPU` Dual-Replica (`--stages "0,1;2,3" --parallel tp_ep` + `VX_DFLASH2_DEVICE=4,5`)**:
  - On `4×` GPUs (`2× TP-EP-2`) or `6×` GPUs (`2× [TP-EP-2 + 1× DFlash2]`) when your workload stays strictly in the mid-batch **`C = 2..16`** band and does not need `900–1,000+ tok/s` single-stream `C = 1` bursts, Dual-Replica eliminates 4-way AllReduce at `C = 2` (`1,247 tok/s`) and reaches `2,357 tok/s` steady (`2,474 tok/s` overlap) at `C = 16`.

### Rule 4 — Always Stay Inside the `100% Static VRAM` Cliff (`98%` vs `100%` VRAM 절벽 주의)
- A model that fits **`100.0%` in static VRAM (`0` expert misses)** is often **`+35%` to `+45%` faster** than a slightly larger tier sitting at `98%` residency (e.g., on `64 GB` PCIe `16+16+32 GB`, `Flash-Next 3.4bpw` [`55.0 GB`] hits **`249.0 tok/s`**, whereas `3.7bpw` [`60.1 GB`] drops to `183.7 tok/s` due to dynamic miss tracking).
- Always run `vx plan` before serving to confirm **`0` expert misses (`V` All-VRAM regime)** at your target `--ctx` and `--slots`:
  ```bash
  ./build-volta/vx plan /path/to/model-00001.gguf --ctx 16384 --slots 4 --notice
  # Hypothetical multi-card check without physical GPUs:
  ./build-volta/vx plan /path/to/model-00001.gguf --cards 16,16,16,16 --ram 128 --ctx 16384 --slots 4 --notice
  ```

### Rule 5 — Pick the Right Acceptance & Sampling Mode for the Task (`작업별 수락 모드 · 온도 · 가드 선택`)

| Workload / 실제 작업 유형 | Recommended Flags / 권장 플래그 조합 | Behavior & Quality Guarantee / 동작 원리 및 품질 보장 |
| :--- | :--- | :--- |
| **Daily Coding, CLI Agents & Fast Q&A**<br>*(일상 코딩 · 에이전트 · 최고 체감 속도)* | `--temperature 0 --lang-guard auto --no-think` *(default `relax` ON)* | Uses default quality-gated relaxed greedy acceptance (`relax_r = 0.30`, `prose = 0.10`), lifting `E[τ]` up to `9–11.6` (`+12~28%` faster on code/JSON) with `0-ULP` kernels. |
| **Math, Benchmarks & Bit-Exact Determinism**<br>*(수학 · 벤치마크 · 100% 무손실 그리디)* | `--temperature 0 --no-relax --lang-guard auto` | **100% Strict Lossless**: Token-for-token identical to non-speculative greedy target decoding (`invariance_mismatches = 0`). |
| **Creative Writing, Translation & Multi-Turn Chat**<br>*(창작 · 자연스러운 번역 · 일상 대화)* | `--temperature 0.7 --top-p 0.95 --lang-guard auto` | Whenever `temperature > 0`, relaxed acceptance turns **OFF automatically** and VoltaXceed runs **100% exact lossless speculative rejection sampling** matching the true target softmax distribution. Keep KV prefix reuse ON (default in `vx serve` / `vx chat`) for near-instant multi-turn TTFT! |
| **Strict JSON Schema / Tool Calling**<br>*(정형 JSON 스키마 · 함수 호출)* | OpenAI `response_format: {"type": "json_schema", ...}` + `--lang-guard auto` | Compiles JSON Schema into an exact GBNF token mask across target & drafter. `--lang-guard auto` automatically steps aside whenever a structured grammar is active so JSON keys/escapes are never altered. (`DMTP-v4` and `DFlash2` both perform strongly here.) |
| **Long-Context (`16K – 128K`) RAG & Repo Review**<br>*(장문 문서 요약 · 대형 코드베이스 분석)* | `--opt-in pf_hi --ctx 32768` *(or `65536` / `131072`)* | `--opt-in pf_hi` accelerates pure Volta Tensor Core prefill by **`~1.35–1.50×`** (up to **`10,355 tok/s` at `4K` / `8,637 tok/s` at `32K`** on `VTQ-4.2bpw` and **`10,149 tok/s` at `4K` / `8,537 tok/s` at `32K`** on `VTQ-5.1bpw`, `4× V100 TP-EP-4`), while default `VX_PREFILL_INTERLEAVE=1` prevents long prompts from stalling concurrent decoders. *(Omit `--opt-in pf_hi` when optimizing strictly for `0-ULP` short-prompt `C=1` decode acceptance; `VX_PF_HI_DENSE64=1` already accelerates `R >= 64` high-batch decode automatically!)* |

---

## 3. Ready-to-Run Production Command Templates / 실전 복사·실행 템플릿

### Template A — `2× V100-16GB` (PCIe or NVLink) High-Speed `Qwen4-35B` OpenAI Server
```bash
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/dflash2_qwen4 --yes

# Works on BOTH NVLink2 and Pure-PCIe 2x V100-16GB rigs!
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1 --parallel tp_ep \
  --slots 4 --ctx 16384 \
  --lang-guard auto --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```
*(No external `DFlash2` directory yet? Omit `VX_DFLASH2_MODEL=...` and `VoltaXceed` will automatically use the built-in `@embedded` Dec-7 MTP drafter bundled inside the GGUF, or pull `DMTP-v4` via `./build-volta/vx pull karwin7664/Qwen4-35B-A3B-KO-DMTP-v4 --dir ./models/dmtp-v4`!)*

### Template B — `4× V100-16GB` NVLink `120B Qwen3.8-Flash-Next` (`64 GB` All-VRAM `128K`-Ready Server)
```bash
./build-volta/vx pull flash-vtq-3.4bpw --dir ./models/flash-vtq34 --yes

# 55.05 GB core fits 100% in 64 GB VRAM with zero expert misses + generous f16 KV headroom
./build-volta/vx serve ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 4 --ctx 32768 \
  --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### Template C — `6× V100-16GB` Unified `4+2` Zero-Restart Server (`VTQ-5.1bpw`: `C=1` `1,002.3 tok/s` $\rightarrow$ `C=48` `3,050.5 tok/s`)
```bash
# Option 1 (Recommended): Single Unified 4+2 Instance (4x NVLink2 TP-EP-4 Target + 2x 64-Slot Dual DFlash2-B16)
# Handles C=1 single-user bursts AND scales seamlessly up to C=32..48 (3,050.5 tok/s on VTQ-5.1bpw; 3,100.8 tok/s on VTQ-4.2bpw) with zero server restarts!
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5 \
VX_BUCKETS_POW2=1 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 48 --rows 512 --max-save 64 --ctx 4096 \
  --lang-guard auto \
  --host 127.0.0.1 --port 8080

# Option 2 (Alternative for strictly mid-batch C=2..16): Dual 3-GPU Replicas (2x [TP-EP-2 + DFlash2])
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
VX_DFLASH2_DEVICE=4,5 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages "0,1;2,3" --parallel tp_ep \
  --slots 8 --rows 64 --ctx 8192 \
  --lang-guard auto --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### Template D — `1× V100-16GB` Single-Card PCIe Workstation (`35B` or `120B` Offload)
```bash
# Option 1: Qwen4-35B (FITQ-4.2bpw AVX2 CPU-lane + GPU hybrid, ~362 tok/s lossless stock)
./build-volta/vx pull qwen4-4.2bpw --dir ./models/qwen4-fitq42 --yes
./build-volta/vx chat ./models/qwen4-fitq42/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00002.gguf \
  --stages 0 --ctx 16384 --lang-guard auto

# Option 2: Qwen3.8-Flash-Next 120B on a single 16 GB V100 (>= 96 GB DDR4 RAM recommended)
./build-volta/vx serve /path/to/VX-P6-Uncensored-FITQ-3.4bpw-00001.gguf \
  --stages 0 --slots 4 --ctx 8192 --opt-in pf_hi --host 127.0.0.1 --port 8080
```

---

## 4. System & Hardware Tuning Checklist / 실기 시스템 튜닝 & 안전 운용 체크리스트

1. **NUMA Binding & HTTP Worker Core Headroom on Dual-Socket Servers (`듀얼 소켓 서버 NUMA 및 코어 배정`)**:
   - Check which NUMA node owns your V100s via `./build-volta/vx probe`, and launch with `numactl --cpunodebind=<NODE> --preferred=<NODE>`.
   - **Important `vx serve` Core Rule**: `vx serve` runs `1` scheduler thread + `N` spinning GPU worker threads + `>= 4` HTTP streaming threads. When using explicit `--physcpubind`, always assign **at least `N_GPU + 6` physical cores** on the local socket so HTTP SSE threads never preempt `TP-EP` GPU spin-wait workers!
2. **Eliminate Cold-Start `PLE` Page-Fault Stalls on Rotational HDDs (`HDD 저장소 사용 시 RAM 프리워밍`)**:
   - Both `Qwen4-35B` (`11.52 GB` `PLE`) and `Flash-Next` (`28.80 GB` `PLE`) `mmap` their per-layer token embedding table in host RAM. If your model directory sits on a rotational HDD rather than NVMe SSD, sequentially pre-warm the shards once after boot so `mmap` never stalls on random HDD seeks (`~3.5×` faster startup and zero mid-decode jitter):
     ```bash
     for f in /path/to/model/*.gguf; do dd if="$f" of=/dev/null bs=32M status=none; done
     ```
3. **Pure Stock (`877.5 MHz`) vs [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) Safe Unlock (`순정 운용 vs 안전 언락 주의사항`)**:
   - **Pure Stock (`877.5 MHz` HBM2)**: Zero tuning required — all tables in [README.md](../README.md) and [docs/BENCHMARKS.md](BENCHMARKS.md) are verified at 100% factory stock clocks (`ECC DBE = 0`).
   - **Optional Safe Unlock ([`volta-doctor`](https://github.com/wjsghk7664/volta-doctor))**:
     - **Power Limit**: Cap active load at **`300 W`** (`sudo nvidia-smi -pl 300`; `350 W` adds heat without meaningful decode gain, as steady decode draws `~275–285 W`), and restore **`200 W`** when idle.
     - **Full-VRAM vs Half-VRAM HBM2 Clock Safety**: A card holding **`12+ GB` VRAM** (`TP-EP-2`, `C=16`, or `120B` models) activates all upper HBM2 FBPA memory banks at higher sustained temperatures (`65–71°C`) and therefore has a **lower Zero-SBE clock ceiling** than a half-filled `6.2 GB`/card `C=1` benchmark! For 24/7 `vx serve` deployments, **always apply your per-card Full-VRAM Zero-SBE NDIV table (`>= 2` NDIV steps below each card's SBE cliff)** and monitor `nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv` (`0, 0`).
4. **External UI / Reverse Proxy Security (`Open WebUI 등 외부 연동 시`)**:
   - By default `vx serve` binds to `127.0.0.1` and blocks cross-origin browser requests without an API key (`HTTP 403`). When connecting browser frontends or Docker containers (e.g., Open WebUI, Continue, Cursor), pass `--api-key <YOUR_SECRET>` (or `VX_API_KEY`) and, for direct browser apps, `--cors-allow-origin http://localhost:<UI_PORT>`.
