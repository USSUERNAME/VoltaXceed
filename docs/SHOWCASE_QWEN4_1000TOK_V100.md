# Breaking 1,000+ tok/s Single-Stream Decode on 2017 NVIDIA Tesla V100 (`sm_70`)
# 2017년형 Tesla V100 (`sm_70`) 단일 요청 `1,002.26 tok/s` 돌파 실측 & 완전 재현 레시피

> **Model**: `Qwen4-35B-A3B-KO` (`VTQ-5.1bpw`, 100% ALL-VRAM experts, `0 B` PCIe offload, `--max-tokens 256` fixed)  
> **Single-Stream (`C=1`) Peak**: **`1,002.26 tok/s`** (`Median 1,002.20 tok/s`, 3/3 measured reps `[1,002.26, 1,001.15, 1,002.20] tok/s`, `E[τ] = 11.59`, `TTFT = 62.0 ms`)  
> **100% Strict Lossless (`C=1`, `--no-relax`)**: **`886.28 tok/s`** EN Code / **`872.72 tok/s`** KO Structured (`invariance_mismatches = 0`)  
> **Multi-Request (`C=16`, `2× 3-GPU` Dual-Replica)**: **`2,356.96 tok/s`** Steady (**`2,473.94 tok/s`** Overlap-Decode)  
> **Pure Prefill (`vx-prefill`, `4× V100 TP-EP-4`)**: **`9,746.2 tok/s`** (`4K`, `0.42 s`) · **`8,470.0 tok/s`** (`20K`, `2.42 s`) · **`8,191.8 tok/s`** (`36K`, `4.50 s`)

<p align="center">
  <img src="../assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on Tesla V100" width="92%" />
</p>

<p align="center">
  <img src="../assets/voltaxceed_qwen4_vtq51_1000tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-5.1bpw Benchmark Summary" width="540" />
</p>

---

## 1. Ecosystem & Components Used / 사용된 핵심 오픈소스 구성요소

| Component / 구성요소 | Role / 역할 | Repository / Link |
| :--- | :--- | :--- |
| **VoltaXceed** | Standalone C++20/CUDA inference engine dedicated to NVIDIA Volta (`sm_70`: Tesla V100 & Titan V) with `TP-EP`, Dual-GPU `DFlash2-B16` Lookahead & Multi-Replica serving | [github.com/wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) |
| **VTQ 1.0** | Clean-room Volta (`sm_70`) `8×128` Quadpair Tensor-Core Lattice Quantization codec & multi-GPU GGUF v3 converter (`0-ULP` Direct-`HMMA.884` decode/prefill) | [github.com/wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) |
| **VTQ-5.1bpw Model** | Pre-quantized `Qwen4-35B-A3B-KO` GGUF v3 weights (`VTQ_T5`, `5.1 bpw`, near-FP16 perplexity; full `2.2 ~ 5.1 bpw` suite available) | [huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) |
| **volta-doctor** | Zero-flash Soft-vBIOS power unlock (`300 W`), per-card Zero-SBE HBM2 silicon-yield cliff prober, and real-time thermal/ECC hardware guard for Tesla V100 (`GV100`) | [github.com/wjsghk7664/volta-doctor](https://github.com/wjsghk7664/volta-doctor) |

---

## 2. Honest Hardware & Environment Disclosure / 정직한 하드웨어 및 통제 환경 명세

We disclose every hardware, clock, power, cooling, and acceptance parameter transparently so results can be evaluated fairly and reproduced reliably.  
모든 클럭·전력·냉각·코어 격리·수락 조건을 숨김없이 투명하게 공개합니다.

### Hardware & Topology (`6× NVIDIA Tesla V100-SXM2-16GB`, NVLink2)
- **Host System**: Dual-socket `AMD EPYC` (`1.0 TiB` DDR4 ECC RAM), GPUs attached to **NUMA Node 5** (`physical cores 40..47`).
- **Model Residency (`100% ALL-VRAM` Experts)**:
  - `Qwen4-35B-A3B-KO` quantized with **`VTQ-5.1bpw`** (`VTQ_T5`): `100%` of MoE experts + dense weights + KV/GDN state reside in V100 HBM2 (`0 B` PCIe expert offload, `expert_misses = 0`).
  - `PLE` (`11.52 GB` `IQ4_NL` per-layer embedding lookup table) is `mmap`-resident in host DDR4 RAM page cache (zero compute bottleneck).
- **Single-Stream (`C = 1`) Topology (`4 + 2` Split across 6 GPUs)**:
  - **Target (`4× V100-SXM2-16GB`, `TP-EP-4`)**: `6.24 GB` VRAM held per card (`2,560` expert slices/card), custom `3-peer` NVLink2 P2P AllReduce + async intermediate-window `TP-EP` commit + lazy reachable-node `l3_walk`.
  - **Speculative Drafter (`2× V100-SXM2-16GB`, Dual-GPU `DFlash2-B16` Lookahead)**: Primary drafter (`worker0` on GPU 4) + asynchronous bonus-token lookahead drafter (`worker2` on GPU 5) with `0-ULP` `M_TILE=32` Q8 MMA64, `KCP = K_CHUNK + 16` bank-conflict-free shared memory, `96 KB` shared carveout, and fused multi-slot batched `SplitK + GDCC/QKV` kernels.
  - **Exclusive Physical CPU Core Isolation**: `numactl --physcpubind=40,41,42,43,44,45 --preferred=5` (`6` dedicated physical Zen2 cores for `main + scheduler + 4× TP-EP` threads) + `VX_DFLASH2_WORKER_CPU=46` and `VX_DFLASH2_WORKER2_CPU=47` (`2` physical cores 100% exclusive to `worker0` & `worker2`, eliminating OS thread migration jitter).
- **Multi-Request (`C = 2, 4, 8, 16`) Topology (`2× 3-GPU` Dual-Replica)**:
  - `--stages "0,1;2,3" --parallel tp_ep` with `VX_DFLASH2_DEVICE="4,5"`:
    - **Replica 0**: `2× V100 TP-EP-2` Target (`12.66 GB`/card, 100% VRAM) + `1× V100` Dedicated `DFlash2-B16` Drafter
    - **Replica 1**: `2× V100 TP-EP-2` Target (`12.66 GB`/card, 100% VRAM) + `1× V100` Dedicated `DFlash2-B16` Drafter
  - Requests are load-balanced `1:1` across replicas (`1+1`, `2+2`, `4+4`, `8+8`).

### Power, Clocks & Thermal/ECC Safety (`volta-doctor` vs Pure Stock)
- **Why Safe Unlock Matters**: Stock V100-SXM2 ships locked at `877.5 MHz` HBM2 (`~900 GB/s`). Because `35B-A3B` MoE decode is HBM2-bandwidth bound, [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) probes each card's exact Zero-SBE silicon cliff without flashing physical vBIOS:
  - **Power Policy**: `300 W` limit during active measurement sprints / `200 W` during inter-rep cooling intervals (and restored to `200 W` immediately upon exit). Measured peak power draw: `~276.8–283.8 W` during decode (`0%` power throttling) and `318.4 W` transient spike during `vx-prefill` FP16 Tensor Core bursts.
  - **Per-Card HBM2 Clocks (`ECC DBE = 0, SBE = 0` verified)**:
    - **`C = 1` (`6.24 GB`/card half-framebuffer footprint, 1-step safety cushion below card cliff)**: `[1053.0, 1093.5, 1080.0, 1080.0, 1093.5, 1107.0] MHz` (`NDIV = [78, 81, 80, 80, 81, 82]`), operating at `27–53°C` (`0` DBE, `0` SBE).
    - **`C = 2..16` & `vx-prefill` (`12.66 GB`/card full-framebuffer sustained load)**: `[1053.0, 1026.0, 1026.0, 1053.0, 1053.0, 1080.0] MHz` (`NDIV = [78, 76, 76, 78, 78, 80]`), operating at `27–71°C` (`0` DBE, `0` SBE). *(Note: pushing `c4/c5` above `1026 MHz` under `12.66 GB` full-card load hits upper-FBPA silicon limits; always respect per-card full-VRAM `volta-doctor` NDIV tables!)*
- **Benchmark Protocol**:
  - Standard `sparkDash` (English) & `sparkDash-KO` (Korean 1:1 difficulty) suites.
  - Fixed **`--max-tokens 256`** (`--ctx 4096`), **`--reps 4`** (`1` warmup excluded + **Best-of-3** & Median reported).
  - **Acceptance Modes Clearly Separated**:
    1. **Default Mode (`T = 0.0`)**: `VoltaXceed` default relaxed speculative acceptance (`relax_r = 0.30` on code/structured/JSON, `relax_r_prose = 0.10` on prose) with `0-ULP` bit-exact kernels and zero lossy `--opt-in` flags.
    2. **100% Strict Lossless (`T = 0.0` & `T = 0.7`, `--no-relax`)**: Token-for-token mathematically identical to non-speculative target greedy/sampling distribution (`invariance_mismatches = 0`).

---

## 3. Verified Benchmark Results / 전 구간 실측 결과

### 3.1 Single-Stream Decode (`C = 1`, `--max-tokens 256`, Best-of-3)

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

> **All 3 Consecutive Measured Reps on `EN Code` (`256` tokens, warmup excluded)**: **`1,002.26 / 1,001.15 / 1,002.20 tok/s`** (`22` verify windows, `254.43 ms` steady decode wall time, `min TTFT = 62.0 ms`).

---

### 3.2 Multi-Request Server Scaling (`C = 2, 4, 8, 16`, `2× 3-GPU` Dual-Replica, `256` tok, `T = 0.0`)

- **Configuration**: `2× [2× V100 TP-EP-2 Target + 1× V100 Dedicated DFlash2-B16 Drafter]` (`--stages "0,1;2,3" --parallel tp_ep --slots 8 --rows 64`), official `sparkDash` `structured_c16.json` & `code_c16.json`.

| Concurrent Requests (`Replica Split`) | `structured_c16` Default (`tok/s`) | `structured_c16` 100% Lossless (`tok/s`) | `code_c16` Default (`tok/s`) | `code_c16` 100% Lossless (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| **`C = 2` (`1 + 1`)** | `1,247.28` | `1,253.74` | `1,179.40` | `1,181.18` |
| **`C = 4` (`2 + 2`)** | `1,272.95` | `1,259.64` | `1,172.85` | `1,169.15` |
| **`C = 8` (`4 + 4`)** | `1,754.40` | `1,761.64` | `1,497.23` | `1,470.18` |
| **`C = 16` (`8 + 8`)** | **`2,356.96`** *(Overlap **`2,458.69`**)* | **`2,350.71`** *(Overlap **`2,473.94`**)* | **`1,808.35`** *(Overlap **`1,856.78`**)* | **`1,751.76`** *(Overlap **`1,780.07`**)* |

---

### 3.3 Pure Prefill Throughput (`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`, `H2D = 0 B`)

| Context Tokens | Pure Prefill Throughput (Best-of-3) | Median Throughput | Elapsed GPU Span | Host-to-Device Offload |
| :--- | ---: | ---: | ---: | ---: |
| **`4K` (`4,096` tokens)** | **`9,746.2 tok/s`** | `9,667.6 tok/s` | **`0.420 s`** | `0.00 GB` (`100% VRAM`) |
| **`16K+` (`20,480` tokens)** | **`8,470.0 tok/s`** | `8,316.9 tok/s` | **`2.418 s`** | `0.00 GB` (`100% VRAM`) |
| **`32K+` (`36,864` tokens)** | **`8,191.8 tok/s`** | `8,190.8 tok/s` | **`4.500 s`** | `0.00 GB` (`100% VRAM`) |

---

## 4. Exact Step-by-Step Reproduction Recipe / 완전 재현 레시피

### Step 1 — Download `VTQ-5.1bpw` Weights & Build `VoltaXceed`
```bash
# 1. Build VoltaXceed for sm_70 (Volta)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
ninja -C build vx vx-prefill

# 2. Download Qwen4-35B-A3B-KO VTQ-5.1bpw and the Block-16 DFlash2 drafter
./build/vx pull qwen4-vtq-5.1bpw --dir ./models/VTQ-5.1bpw --yes
./build/vx pull qwen4-dflash2-b16 --dir ./models/DFlash2-B16 --yes

# 3. (Optional) Generate deterministic 16K / 32K long-context token fixtures for Step 4 pure-prefill benchmarking
python3 ./benchmarks/prompts/qwen4_35b/gen_long_ctx.py
```

### Step 2 — (Optional) Apply `volta-doctor` Per-Card Zero-SBE Safe Unlock
> Always probe your own cards' Zero-SBE HBM2 silicon limits first using [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor), and restore `200 W` + baseline clocks after benchmarking.

```bash
# Sprint power cap (300 W); restore to 200 W after benchmarking
sudo nvidia-smi -i 0,1,2,3,4,5 -pl 300

# Apply per-card 1-step cushion HBM2 NDIVs verified for 0 SBE / 0 DBE on C=1 (6.24 GB/card)
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c3:00.0 --ndiv 78   # 1053.0 MHz
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c4:00.0 --ndiv 81   # 1093.5 MHz
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c5:00.0 --ndiv 80   # 1080.0 MHz
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c6:00.0 --ndiv 80   # 1080.0 MHz
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c7:00.0 --ndiv 81   # 1093.5 MHz
sudo /usr/local/sbin/v100-hbm-ndiv --card 0000:c8:00.0 --ndiv 82   # 1107.0 MHz
```

### Step 3 — Reproduce `1,000+ tok/s` Single-Stream (`C = 1`) Decode
> All Volta `VTQ` direct/dense/AllReduce kernels (`VX_VTQ_DIRECT_GU/DN=2`, `VX_VTQ_PREP_ONCE=1`, `VX_VTQ_HC_REDUCE=4`, `VX_VTQ_LOCAL_SPLIT=3`, `VX_VTQ_LL16_EAGER=1`, `VX_VTQ_LL16_3PEER=1`, `VX_VTQ_GDN_STAGE4=1`) and `DFlash2-B16` dual-GPU lookahead defaults (`VX_DFLASH2_BLOCK=16`, `VX_DFLASH2_SOLO_LOOKAHEAD=auto` on `DEVICE2` + `--slots 1`) are enabled **out of the box** — only hardware device assignment and optional NUMA core pinning are specified below:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3,4,5,1,0          # 0..3 = TP-EP-4 Target, 4 & 5 = Dual-GPU DFlash2-B16
export VX_DFLASH2_MODEL=./models/DFlash2-B16
export VX_DFLASH2_VOCAB=./assets/qwen4_ko_vocab64k_ids.txt  # Optional 64K sprint head (omit for auto 128K EN+KO)
export VX_DFLASH2_DEVICE=4
export VX_DFLASH2_DEVICE2=5
export VX_DFLASH2_WORKER_CPU=46                  # Optional: exclusive physical core for worker0
export VX_DFLASH2_WORKER2_CPU=47                 # Optional: exclusive physical core for worker2

# Bind main + scheduler + 4x TP-EP threads to 6 dedicated physical cores (40..45) on NUMA 5:
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --n 1 --slots 1 --rows 16 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c1_1000tok_result.json
# Add `--no-relax` for 100% Strict Lossless mode (886.3 tok/s EN Code / 872.7 tok/s KO Structured).
```

### Step 4 — Reproduce `C = 2, 4, 8, 16` Multi-Request Dual-Replica (`2,357 tok/s` Steady / `2,474 tok/s` Overlap) & `vx-prefill`
```bash
# Clear single-stream dual-drafter env overrides if continuing in the same shell after Step 3
unset VX_DFLASH2_DEVICE2 VX_DFLASH2_WORKER_CPU VX_DFLASH2_WORKER2_CPU

# Apply verified full-VRAM (12.66 GB/card) safe HBM2 table (/etc/v100-hbm-clock.conf)
sudo /usr/local/sbin/v100-hbm-clock apply

# 2x 3-GPU Dual-Replica (Replica 0: GPUs 0,1 + Drafter 4; Replica 1: GPUs 2,3 + Drafter 5)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5,1,0 \
VX_DFLASH2_MODEL=./models/DFlash2-B16 \
VX_DFLASH2_VOCAB=./assets/qwen4_ko_vocab64k_ids.txt \
VX_DFLASH2_DEVICE=4,5 \
numactl --cpunodebind=5 --preferred=5 \
  ./build/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages "0,1;2,3" --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json \
  --n 2,4,8,16 --slots 8 --rows 64 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c2_16_dual_replica.json

# Pure Prefill (4K / 16K+ / 32K+, separated from TTFT)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
numactl --cpunodebind=5 --preferred=5 \
  ./build/vx-prefill prefill ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts ./benchmarks/prompts/qwen4_35b/ctx_4k.tok,./benchmarks/prompts/qwen4_35b/ctx_16k.tok,./benchmarks/prompts/qwen4_35b/ctx_32k.tok \
  --bench 4

# Restore 200 W baseline power limit & default clocks
sudo nvidia-smi -i 0,1,2,3,4,5 -pl 200
sudo /usr/local/sbin/v100-app-clock default
sudo /usr/local/sbin/v100-hbm-clock apply
```
