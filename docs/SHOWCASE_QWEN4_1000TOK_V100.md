# Breaking 1,002.26 tok/s Single-Stream Decode & 10,148.6 tok/s 4K Pure Prefill on 2017 NVIDIA Tesla V100 (`sm_70`, `VTQ-5.1bpw`)
# 2017년형 Tesla V100 (`sm_70`) `VTQ-5.1bpw` 단일 스트림 `1,002.26 tok/s` 디코드 · `4K` 순수 프리필 `10,148.6 tok/s` 돌파 실측 및 완전 재현 레시피

> **Flagship Model**: `Qwen4-35B-A3B-KO` **`VTQ-5.1bpw`** (`100% ALL-VRAM` experts, `0 B` PCIe offload, `--max-tokens 256` fixed)  
> **Single-Stream (`C = 1`) Peak (`VTQ-5.1bpw`)**: **`1,002.26 tok/s`** (`Median 1,002.20 tok/s`, 3/3 consecutive measured reps `[1,002.26, 1,001.15, 1,002.20] tok/s`, `E[τ] = 11.59`, `TTFT = 62.0 ms`)  
> **100% Strict Lossless (`C = 1`, `--no-relax`, 1:1 `sample_token_ids` parity vs `--draft 0` target)**: **`886.28 tok/s`** (`EN Code`, `E[τ] = 8.32`) · **`872.72 tok/s`** (`KO Structured`, `E[τ] = 9.11`)  
> **`T = 0.7` Strict Lossless Sampling (`C = 1`, `--no-relax`)**: **`804.50 tok/s`** (`KO Structured`, `E[τ] = 9.33`) · **`768.62 tok/s`** (`EN Structured`) · **`763.28 tok/s`** (`EN Code`)  
> **Pure Prefill (`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`)**: **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7 tok/s`** (`16K`, `1.883 s`) · **`8,537.0 tok/s`** (`32K`, `3.838 s`, `H2D = 0 B`)

<p align="center">
  <img src="../assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on Tesla V100" width="92%" />
</p>

<p align="center">
  <img src="../assets/voltaxceed_qwen4_vtq51_1000tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-5.1bpw 1,002.26 tok/s Mobile Summary" width="58%" />
</p>

---

## 1. Ecosystem & Components Used / 사용된 핵심 오픈소스 구성요소

| Component / 구성요소 | Role / 역할 | Repository / Link |
| :--- | :--- | :--- |
| **VoltaXceed** | Standalone C++20/CUDA inference engine dedicated to NVIDIA Volta (`sm_70`: Tesla V100 & Titan V) with `TP-EP` and Dual-GPU `DFlash2-B16` speculative lookahead | [github.com/wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) |
| **VTQ 1.0** | Clean-room Volta (`sm_70`) `8×128` Quadpair Tensor-Core Lattice Quantization codec & multi-GPU GGUF v3 converter (`0-ULP` Direct-`HMMA.884` parity on `Qwen4-35B-A3B` `n_ff = 512` and `< 1e-3` max relative error on general `n_ff` shapes across `VTQ_T2..T5`) | [github.com/wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) |
| **VTQ-5.1bpw Model** | Pre-quantized `Qwen4-35B-A3B-KO` GGUF v3 weights (`VTQ_T5` `5.1 bpw`, full `2.2 ~ 5.1 bpw` suite available) | [huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) |
| **volta-doctor** | Zero-flash Soft-vBIOS power unlock (`300 W`), per-card Zero-SBE HBM2 silicon-yield cliff prober, and real-time thermal/ECC hardware guard for Tesla V100 (`GV100`) | [github.com/wjsghk7664/volta-doctor](https://github.com/wjsghk7664/volta-doctor) |

---

## 2. Honest Hardware & Environment Disclosure / 정직한 하드웨어 및 통제 환경 명세

We disclose every hardware, clock, power, cooling, and acceptance parameter transparently so results can be evaluated fairly and reproduced reliably.  
모든 클럭·전력·냉각·코어 격리·수락 조건을 숨김없이 투명하게 공개합니다.

### Hardware & `4 + 2` 6-GPU Topology (`6× NVIDIA Tesla V100-SXM2-16GB`)
- **Host System**: Dual-socket `AMD EPYC` (`1.0 TiB` DDR4 ECC RAM), GPUs attached to **NUMA Node 5** (`physical cores 40..47`).
- **Model Residency (`100% ALL-VRAM` Experts, `0 B` PCIe Offload)**:
  - `Qwen4-35B-A3B-KO` quantized with **`VTQ-5.1bpw`** (`5.16 GB` experts/card): `100%` of MoE experts + dense weights + KV/GDN state reside in V100 HBM2 (`6.24 GB`/card at `C = 1`, `expert_misses = 0`).
  - `PLE` (`11.52 GB` `IQ4_NL` per-layer embedding lookup table) is `mmap`-resident in host DDR4 RAM page cache (zero compute bottleneck).
- **`4 + 2` Single-Stream Lookahead Topology**:
  - **Target (`4× V100-SXM2-16GB` NVLink2 `TP-EP-4`)**: `2,560` expert slices/card, `VTQ` Direct-`HMMA.884` register-codebook kernels, and `3-peer` NVLink2 `LL16` AllReduce.
  - **Speculative Drafter (`2× V100-SXM2-16GB` Dual-GPU `DFlash2-B16`)**: `worker0` (GPU 4) + asynchronous bonus-token lookahead `worker2` (GPU 5), pre-drafting the next `16`-token block in parallel while the 4 target V100s verify the current window.
  - **Exclusive Physical CPU Core Isolation**: `numactl --physcpubind=40,41,42,43,44,45 --preferred=5` (`6` physical Zen2 cores for `main + scheduler + 4× TP-EP` threads) + `VX_DFLASH2_WORKER_CPU=46` and `VX_DFLASH2_WORKER2_CPU=47` (`2` physical cores 100% exclusive to `worker0` & `worker2`).

### Power, Clocks & Thermal/ECC Safety (`volta-doctor` vs Pure Stock)
- **Power Policy**: `300 W` cap during active measurement sprints / `200 W` during inter-run cooling intervals (restored to `200 W` immediately upon exit; `0%` power throttling).
- **Per-Card HBM2 Clocks (`ECC DBE = 0` verified)**:
  - **`C = 1` Single-Stream Decode (`6.24 GB`/card on `VTQ-5.1bpw`, 1-step cushion below per-card silicon cliff)**: `[1053.0, 1093.5, 1080.0, 1080.0, 1093.5, 1107.0] MHz` (`NDIV = [78, 81, 80, 80, 81, 82]`), `27–53°C`.
  - **Pure Prefill (`vx-prefill` up to `32K` context, 2-step full-VRAM safe table)**: `[1053.0, 1026.0, 1026.0, 1053.0, 1053.0, 1080.0] MHz` (`NDIV = [78, 76, 76, 78, 78, 80]`), `29–62°C` (`0` DBE).
- **Benchmark Protocol**:
  - Official `sparkDash` (English) & `sparkDash-KO` (Korean 1:1 difficulty) single-stream suites (`--max-tokens 256`, `--ctx 4096`, `--reps 4` = `1` warmup excluded + **Best-of-3** & Median reported), with Free JSON (`json_c1.json`) and Schema-Guided JSON (`json_guided_c1.json`) separated.
  - **Acceptance Modes Clearly Separated**:
    1. **Default Mode (`T = 0.0`)**: Default quality-gated relaxed speculative acceptance (`relax_r = 0.30` on code/structured/JSON, `relax_r_prose = 0.10` on prose).
    2. **100% Strict Lossless (`T = 0.0` & `T = 0.7`, `--no-relax`)**: Mathematically lossless greedy parity (`T = 0.0`, 1:1 token-sequence match against non-speculative `--draft 0` target decoding) and lossless rejection-sampling target-distribution preservation (`T = 0.7`).

---

## 3. Verified Benchmark Results / 전 구간 실측 결과 (`VTQ-5.1bpw`)

### 3.1 `VTQ-5.1bpw` Single-Stream Decode (`C = 1`, `--max-tokens 256`, Best-of-3)

| Domain / 도메인 | Prompt Set | Default (`T=0.0`, `R=0.30/0.10`) | `E[τ]` | 100% Strict Lossless (`T=0.0`, `--no-relax`) | `E[τ]` | `T=0.7` Strict Lossless (`--no-relax`) | `E[τ]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EN Code (`binary_search`)** | `sparkDash` | **`1,002.26 tok/s`** *(med `1,002.20`)* | **`11.59`** | **`886.28 tok/s`** *(med `860.27`)* | `8.32` | **`763.28 tok/s`** | `7.08` |
| **EN Structured (`1→200`)** | `sparkDash` | **`854.08 tok/s`** *(med `848.40`)* | `8.90` | **`823.22 tok/s`** *(med `816.52`)* | `8.69` | **`768.62 tok/s`** | `8.90` |
| **EN JSON (Free)** | `sparkDash` | **`546.55 tok/s`** *(med `538.81`)* | `5.17` | **`565.57 tok/s`** *(med `527.91`)* | `5.17` | **`466.86 tok/s`** | `4.61` |
| **EN JSON (Schema-Guided)** | `sparkDash` | **`418.69 tok/s`** *(med `375.95`)* | `4.75` | **`429.24 tok/s`** *(med `370.14`)* | `4.78` | **`401.23 tok/s`** | `4.72` |
| **EN Prose (Hash-Map)** | `sparkDash` | **`424.14 tok/s`** *(med `411.12`)* | `3.59` | **`332.02 tok/s`** *(med `329.16`)* | `2.84` | **`317.15 tok/s`** | `2.82` |
| **KO Structured (`1→200`)** | `sparkDash-KO` | **`854.63 tok/s`** *(med `851.35`)* | `9.11` | **`872.72 tok/s`** *(med `858.81`)* | **`9.11`** | **`804.50 tok/s`** | **`9.33`** |
| **KO Code (`binary_search`)** | `sparkDash-KO` | **`826.13 tok/s`** *(med `754.05`)* | `8.90` | **`777.99 tok/s`** *(med `763.94`)* | `8.69` | **`673.80 tok/s`** | `7.22` |
| **KO JSON (Free)** | `sparkDash-KO` | **`603.15 tok/s`** *(med `602.28`)* | `6.22` | **`500.79 tok/s`** *(med `486.00`)* | `4.78` | **`606.27 tok/s`** | `6.38` |
| **KO JSON (Schema-Guided)** | `sparkDash-KO` | **`409.92 tok/s`** *(med `366.91`)* | `4.81` | **`392.58 tok/s`** *(med `391.51`)* | `4.87` | **`423.12 tok/s`** | `5.31` |
| **KO Prose (Hash-Map)** | `sparkDash-KO` | **`348.61 tok/s`** *(med `343.86`)* | `3.14` | **`320.41 tok/s`** *(med `315.36`)* | `2.85` | **`309.68 tok/s`** | `2.92` |

> **All 3 Consecutive Measured Reps on `VTQ-5.1bpw` `EN Code` (`256` tokens, warmup excluded)**: **`1,002.26 / 1,001.15 / 1,002.20 tok/s`** (`Median 1,002.20 tok/s`, `22` verify windows, `min TTFT = 62.0 ms`, `ECC DBE = 0`).

---

### 3.2 Pure Prefill Throughput (`vx-prefill`, `VTQ-5.1bpw`, `4× V100 TP-EP-4`, `--opt-in pf_hi`, `H2D = 0 B`)

| Context Tokens | `VTQ-5.1bpw` Best-of-3 (`Median`) | Elapsed Time | Host-to-Device Offload |
| :--- | ---: | ---: | :--- |
| **`4K` (`4,096` tokens)** | **`10,148.6 tok/s`** *(`9,652.0`)* | **`0.404 s`** | `0.00 GB` (`100% VRAM`) |
| **`16K` (`16,384` tokens)** | **`8,699.7 tok/s`** *(`8,560.6`)* | **`1.883 s`** | `0.00 GB` (`100% VRAM`) |
| **`32K` (`32,768` tokens)** | **`8,537.0 tok/s`** *(`8,533.3`)* | **`3.838 s`** | `0.00 GB` (`100% VRAM`) |

---

## 4. Exact Step-by-Step Reproduction Recipe / 완전 재현 레시피

### Step 1 — Build `VoltaXceed` & Download `VTQ-5.1bpw` + `DFlash2-B16`
```bash
# 1. Build VoltaXceed for sm_70 (Volta)
cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build-volta vx vx-prefill

# 2. Download Qwen4-35B-A3B-KO VTQ-5.1bpw weights and the Block-16 DFlash2 drafter
./build-volta/vx pull karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw --dir ./models/VTQ-5.1bpw --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/DFlash2-B16 --yes

# 3. Generate 16K & 32K long-context prefill token files (`ctx_4k.tok` is included in the repo)
python3 ./benchmarks/prompts/qwen4_35b/gen_long_ctx.py
```

### Step 2 — (Optional) Apply `volta-doctor` Per-Card Zero-SBE Safe Unlock
> Always probe your own cards' Zero-SBE HBM2 silicon limits first using [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor), and restore `200 W` + baseline clocks after benchmarking.

```bash
# Sprint power cap (300 W) + max application SM boost; restore 200 W after benchmarking
sudo nvidia-smi -i 0,1,2,3,4,5 -pl 300
sudo /usr/local/sbin/v100-app-clock max
sudo /usr/local/sbin/v100-hbm-clock apply
```

### Step 3 — Reproduce `1,002.26 tok/s` Single-Stream (`C = 1`) Peak & `10,148.6 tok/s` Pure Prefill (`VTQ-5.1bpw`)
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3,4,5,1,0          # 0..3 = 4x V100 NVLink2 TP-EP-4, 4 & 5 = Dual V100 DFlash2-B16
export VX_DFLASH2_MODEL=./models/DFlash2-B16
export VX_DFLASH2_VOCAB=./assets/qwen4_ko_vocab64k_ids.txt
export VX_DFLASH2_DEVICE=4
export VX_DFLASH2_DEVICE2=5
export VX_DFLASH2_BLOCK=16
export VX_DFLASH2_WORKER_CPU=46
export VX_DFLASH2_WORKER2_CPU=47

# 1. C=1 Single-Stream Peak on VTQ-5.1bpw (omit --opt-in pf_hi for 0-ULP C=1 trajectory)
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build-volta/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --n 1 --slots 1 --rows 16 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c1_1000tok_result.json
# Add `--no-relax` for 100% Strict Lossless greedy mode (`886.28 tok/s`), or `--temperature 0.7 --no-relax` for lossless rejection sampling (`763.28 tok/s`).
# To verify 1:1 greedy token-ID parity between DFlash2 (`--no-relax`) and non-speculative target decoding (`VX_DFLASH2_MODEL="" --draft 0 --no-relax`):
#   run once with `--no-relax --reps 1 --out ./c1_dflash2_lossless.json` and once with `VX_DFLASH2_MODEL="" ... --draft 0 --no-relax --reps 1 --out ./c1_target_ref.json`,
#   then compare `runs[0].requests[0].sample_token_ids` (exact 1:1 token-ID array equality):
#   python3 -c 'import json; a=json.load(open("c1_dflash2_lossless.json"))["runs"][0]["requests"][0]["sample_token_ids"]; b=json.load(open("c1_target_ref.json"))["runs"][0]["requests"][0]["sample_token_ids"]; assert a==b and len(a)==256, (len(a),len(b)); print("PASS: 256/256 token IDs identical")'

# 2. Pure Prefill on VTQ-5.1bpw (4K: 10,148.6 tok/s · 16K: 8,699.7 tok/s · 32K: 8,537.0 tok/s, separated from TTFT)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
numactl --cpunodebind=5 --preferred=5 \
  ./build-volta/vx-prefill prefill ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts ./benchmarks/prompts/qwen4_35b/ctx_4k.tok,./benchmarks/prompts/qwen4_35b/ctx_16k.tok,./benchmarks/prompts/qwen4_35b/ctx_32k.tok \
  --max-requests 1 --max-context 33792 --bench 4

# 3. Restore 200 W baseline power limit & default clocks
sudo nvidia-smi -i 0,1,2,3,4,5 -pl 200
sudo /usr/local/sbin/v100-app-clock default
sudo /usr/local/sbin/v100-hbm-clock apply
```
