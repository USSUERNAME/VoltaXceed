# Breaking 1,002.26 tok/s Single-Stream & 3,050.51 tok/s Unified Multi-Request Decode on 2017 NVIDIA Tesla V100 (`sm_70`, `VTQ-5.1bpw`)
# 2017년형 Tesla V100 (`sm_70`) `VTQ-5.1bpw` 단일 요청 `1,002.26 tok/s` · 무재시작 `4+2` 다중 요청 `3,050.51 tok/s` · `4K` 프리필 `10,148.6 tok/s` 돌파 실측 및 완전 재현 레시피

> **Primary Flagship Model**: `Qwen4-35B-A3B-KO` **`VTQ-5.1bpw`** *(+ companion `VTQ-4.2bpw`, `100% ALL-VRAM` experts, `0 B` PCIe offload, `--max-tokens 256` fixed)*  
> **Single-Stream (`C=1`) Peak (`VTQ-5.1bpw`)**: **`1,002.26 tok/s`** (`Median 1,002.20 tok/s`, 3/3 measured reps `[1,002.26, 1,001.15, 1,002.20] tok/s`, `E[τ] = 11.59`, `TTFT = 62.0 ms`)  
> **Zero-Restart Unified `4+2` (`C=1 -> C=48`, Single Server Instance)**:  
> - **`VTQ-5.1bpw` (Flagship)**: **`C=1` `1,002.26 tok/s`** (`884.77 tok/s` on conservative `1,026 MHz` full-VRAM table) $\rightarrow$ **`C=32` `3,010.26 tok/s`** (`Steady 2,647.92`) $\rightarrow$ **`C=48` `3,050.51 tok/s` Overlap** (`Median 3,044.95`, **`2,646.36 tok/s` Steady**, `E[τ] = 392.17 tok/win`)  
> - **`VTQ-4.2bpw` (Companion)**: **`C=1` `934.26 tok/s`** (`1,026 MHz` safe full-VRAM table) $\rightarrow$ **`C=32` `3,052.63 tok/s`** (`Steady 2,681.31`) $\rightarrow$ **`C=48` `3,100.78 tok/s` Overlap** (`Median 3,094.50`, **`2,693.26 tok/s` Steady**, `E[τ] = 405.10 tok/win`)  
> **100% Strict Lossless (`C=1`, `--no-relax`)**: **`886.28 tok/s`** (`VTQ-5.1bpw`) / **`805.53 tok/s`** (`VTQ-4.2bpw`) (`invariance_mismatches = 0`)  
> **Pure Prefill (`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`)**: **`10,148.6 tok/s`** (`VTQ-5.1bpw` `4K`, `0.404 s`) · **`8,699.7 tok/s`** (`16K`) · **`8,537.0 tok/s`** (`32K`) *(companion `VTQ-4.2bpw`: `10,354.6 / 8,810.3 / 8,637.3 tok/s`)*

<p align="center">
  <img src="../assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on Tesla V100" width="92%" />
</p>

<p align="center">
  <img src="../assets/voltaxceed_qwen4_vtq51_1000tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-5.1bpw Benchmark Summary" width="48%" />
  &nbsp;
  <img src="../assets/voltaxceed_qwen4_vtq42_3100tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-4.2bpw 3,100+ tok/s Unified 4+2 Benchmark Summary" width="48%" />
</p>

---

## 1. Ecosystem & Components Used / 사용된 핵심 오픈소스 구성요소

| Component / 구성요소 | Role / 역할 | Repository / Link |
| :--- | :--- | :--- |
| **VoltaXceed** | Standalone C++20/CUDA inference engine dedicated to NVIDIA Volta (`sm_70`: Tesla V100 & Titan V) with `TP-EP`, 64-Slot Dual-GPU `DFlash2-B16` Lookahead/Pre-Draft & Multi-Replica serving | [github.com/wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) |
| **VTQ 1.0** | Clean-room Volta (`sm_70`) `8×128` Quadpair Tensor-Core Lattice Quantization codec & multi-GPU GGUF v3 converter (`0-ULP` Direct-`HMMA.884` decode/prefill across `VTQ_T2..T5`) | [github.com/wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) |
| **VTQ-5.1bpw & VTQ-4.2bpw Models** | Pre-quantized `Qwen4-35B-A3B-KO` GGUF v3 weights (`VTQ_T5` `5.1 bpw` & `VTQ_T3P5` `4.2 bpw`, full `2.2 ~ 5.1 bpw` suite available) | [huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)<br>[huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) |
| **volta-doctor** | Zero-flash Soft-vBIOS power unlock (`300 W`), per-card Zero-SBE HBM2 silicon-yield cliff prober, and real-time thermal/ECC hardware guard for Tesla V100 (`GV100`) | [github.com/wjsghk7664/volta-doctor](https://github.com/wjsghk7664/volta-doctor) |

---

## 2. Honest Hardware & Environment Disclosure / 정직한 하드웨어 및 통제 환경 명세

We disclose every hardware, clock, power, cooling, and acceptance parameter transparently so results can be evaluated fairly and reproduced reliably.  
모든 클럭·전력·냉각·코어 격리·수락 조건을 숨김없이 투명하게 공개합니다.

### Hardware & Unified `4 + 2` 6-GPU Topology (`6× NVIDIA Tesla V100-SXM2-16GB`)
- **Host System**: Dual-socket `AMD EPYC` (`1.0 TiB` DDR4 ECC RAM), GPUs attached to **NUMA Node 5** (`physical cores 40..47`).
- **Model Residency (`100% ALL-VRAM` Experts, `0 B` PCIe Offload)**:
  - `Qwen4-35B-A3B-KO` quantized with **`VTQ-5.1bpw`** (`5.16 GB` experts/card) and **`VTQ-4.2bpw`** (`4.15 GB` experts/card): `100%` of MoE experts + dense weights + `48 slots × 4,096 ctx` KV/GDN state reside in V100 HBM2 (`9.2–9.7 GB`/card on `4.2bpw`; `11.0–12.0 GB`/card on `5.1bpw`, `expert_misses = 0`).
  - `PLE` (`11.52 GB` `IQ4_NL` per-layer embedding lookup table) is `mmap`-resident in host DDR4 RAM page cache (zero compute bottleneck).
- **Single Unified `4 + 2` Server Topology (`Zero Server Restart` across `C = 1 .. 48`)**:
  - **Target (`4× V100-SXM2-16GB` NVLink2 `TP-EP-4`)**: `2,560` expert slices/card, `VTQ_T2..T5` Direct-`HMMA.884` up to `R = 512` (`kMaxCells = 5,120`), `1-pass 8-tokens-per-MMA` L2-resident Hyper-Connection (`HI_ONLY`, `4.19 MB` at `R=256` inside V100's `6 MB` L2), `3-peer` NVLink2 `LL16` AllReduce for `R <= 32`, and fence-free `128-CTA` 2-phase `RSAG` (`Reduce-Scatter + All-Gather`) NVLink2 `LL16` AllReduce for `R >= 64`.
  - **Speculative Drafter (`2× V100-SXM2-16GB`, 64-Slot Dual-GPU `DFlash2-B16`)**:
    - At **`C = 1`**: `worker0` (GPU 4) + asynchronous bonus-token lookahead `worker2` (GPU 5).
    - At **`C = 2 .. 48`**: 1-pass asynchronous Layer-36 multi-slot tap D2H overlap + 50/50 sharded parallel Dual-GPU `DFlash2-B16` pre-drafting (`24 + 24` concurrent slots at `C = 48`, `kMaxBatchReqs = 64`, `kMaxBatchRows = 1,024`).
  - **Exclusive Physical CPU Core Isolation**: `numactl --physcpubind=40,41,42,43,44,45 --preferred=5` (`6` physical Zen2 cores for `main + scheduler + 4× TP-EP` threads) + `VX_DFLASH2_WORKER_CPU=46` and `VX_DFLASH2_WORKER2_CPU=47` (`2` physical cores 100% exclusive to `worker0` & `worker2`).
- **Optional `2× 3-GPU` Dual-Replica Mode (`C = 2 .. 16` Alternative)**:
  - `--stages "0,1;2,3" --parallel tp_ep` with `VX_DFLASH2_DEVICE="4,5"` (`2× [TP-EP-2 + 1× DFlash2]`, `1:1` request split), useful specifically when serving mid-concurrency `C = 2..16` (`2,473.9 tok/s` Overlap / `2,357.0 tok/s` Steady @ `C=16`) without needing `C = 1` `934–1,002 tok/s` or `C = 32..48` `3,051–3,101 tok/s`.

### Power, Clocks & Thermal/ECC Safety (`volta-doctor` vs Pure Stock)
- **Power Policy**: `300 W` cap during active measurement sprints / `200 W` during inter-run cooling intervals (restored to `200 W` immediately upon exit). Measured steady decode draw is `~276–284 W` (`0%` power throttling; `3/3` consecutive `C=48` reps sustain `3,066–3,101 tok/s`).
- **Per-Card HBM2 Clocks (`ECC DBE = 0` verified)**:
  - **`C = 1` Half-VRAM Sprint (`6.24 GB`/card on `VTQ-5.1bpw`, 1-step cushion below card cliff)**: `[1053.0, 1093.5, 1080.0, 1080.0, 1093.5, 1107.0] MHz` (`NDIV = [78, 81, 80, 80, 81, 82]`), `27–53°C`.
  - **Unified Full-VRAM Safe Table (ALL `VTQ-4.2bpw` `C = 1..48` runs, ALL `VTQ-5.1bpw` `C = 2..48` runs, and ALL `vx-prefill` runs)**: `[1053.0, 1026.0, 1026.0, 1053.0, 1053.0, 1080.0] MHz` (`NDIV = [78, 76, 76, 78, 78, 80]`), `29–71°C` (`0` DBE).
- **Benchmark Protocol**:
  - Official `sparkDash` (English) & `sparkDash-KO` (Korean 1:1 difficulty) suites (`--max-tokens 256`, `--ctx 4096`, `--reps 4` = `1` warmup excluded + **Best-of-3** & Median reported).
  - **Acceptance Modes Clearly Separated**:
    1. **Default Mode (`T = 0.0`)**: Default quality-gated relaxed speculative acceptance (`relax_r = 0.30` on code/structured/JSON, `relax_r_prose = 0.10` on prose).
    2. **100% Strict Lossless (`T = 0.0` & `T = 0.7`, `--no-relax`)**: Mathematically lossless greedy/rejection-sampling parity with the non-speculative target distribution (`invariance_mismatches = 0`).

---

## 3. Verified Benchmark Results / 전 구간 실측 결과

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

> **All 3 Consecutive Measured Reps on `VTQ-5.1bpw` `EN Code` (`256` tokens, warmup excluded, `1,053–1,107 MHz` `C=1` Half-VRAM 1-step safe clocks)**: **`1,002.26 / 1,001.15 / 1,002.20 tok/s`** (`22` verify windows, `min TTFT = 62.0 ms`). A/B verification of the new Unified `4+2` binary against the pre-PR-#32 binary at identical `1,026 MHz` clocks confirms **`0.00%` single-stream regression** (`884.77` vs `884.41 tok/s`, `3/3` reps `[884.77, 884.46, 883.89]`, `E[τ] = 10.24`). Under the conservative `1,026 MHz` Full-VRAM unified `16`-slot server (`--slots 16 --rows 256`), `VTQ-5.1bpw` `C=1` sustains **`846.97 tok/s`** (`EN Code`), **`811.09 tok/s`** (`KO Code`), **`794.34 tok/s`** (`KO Struct`), **`740.05 tok/s`** (`EN Struct`), and **`790.55 / 758.64 tok/s`** (`100% Strict Lossless` `T=0.0 / T=0.7`).

---

### 3.2 `VTQ-4.2bpw` Unified `4+2` 16-Slot Single-Stream Decode (`C = 1`, `1,026 MHz` Safe Full-VRAM Clocks, Zero-Restart)

All `VTQ-4.2bpw` `C = 1` domains below were measured directly on the **16-slot unified `4+2` server configuration (`--slots 16 --rows 256`, `1,026–1,080 MHz` full-VRAM safe clock table)**:

| Domain / 도메인 | Prompt Set | Default (`T=0.0`, `R=0.30/0.10`) | `E[τ]` | 100% Strict Lossless (`T=0.0`, `--no-relax`) | `E[τ]` | `T=0.7` Strict Lossless (`--no-relax`) | `E[τ]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EN Code (`binary_search`)** | `sparkDash` | **`925.53 tok/s`** *(med `886.55`; `c16@1`: **`934.26`**)* | **`11.13`** | **`805.53 tok/s`** *(med `754.53`)* | `9.14` | **`680.34 tok/s`** *(med `593.49`)* | `7.25` |
| **EN Structured (`1→200`)** | `sparkDash` | **`747.85 tok/s`** *(med `733.02`; `c16@1`: **`782.69`**)* | `8.83` | **`754.02 tok/s`** *(med `732.20`)* | `8.73` | **`753.18 tok/s`** *(med `740.67`)* | `9.25` |
| **EN JSON (Free)** | `sparkDash` | **`512.89 tok/s`** *(med `505.95`)* | `5.45` | **`425.44 tok/s`** *(med `424.09`)* | `4.60` | **`462.41 tok/s`** *(med `453.12`)* | `4.86` |
| **EN JSON (Schema-Guided)** | `sparkDash` | **`385.26 tok/s`** *(med `379.45`)* | `4.54` | **`388.14 tok/s`** *(med `376.29`)* | `4.57` | **`377.19 tok/s`** *(med `371.88`)* | `4.68` |
| **EN Prose (Hash-Map)** | `sparkDash` | **`379.45 tok/s`** *(med `360.24`)* | `3.20` | **`329.62 tok/s`** *(med `317.71`)* | `2.84` | **`317.20 tok/s`** *(med `284.14`)* | `2.71` |
| **KO Code (`binary_search`)** | `sparkDash-KO` | **`830.32 tok/s`** *(med `794.58`; `c16@1`: **`834.22`**)* | **`10.03`** | **`731.82 tok/s`** *(med `718.03`)* | `9.25` | **`702.97 tok/s`** *(med `684.32`)* | `8.44` |
| **KO Structured (`1→200`)** | `sparkDash-KO` | **`798.12 tok/s`** *(med `789.85`; `c16@1`: **`801.92`**)* | `9.37` | **`751.43 tok/s`** *(med `747.67`)* | `9.14` | **`768.79 tok/s`** *(med `760.21`)* | **`9.48`** |
| **KO JSON (Free)** | `sparkDash-KO` | **`654.12 tok/s`** *(med `577.43`)* | `6.80` | **`555.17 tok/s`** *(med `532.33`)* | `6.45` | **`563.98 tok/s`** *(med `556.59`)* | `6.19` |
| **KO JSON (Schema-Guided)** | `sparkDash-KO` | **`458.72 tok/s`** *(med `448.04`)* | `6.30` | **`457.20 tok/s`** *(med `449.03`)* | `6.19` | **`468.74 tok/s`** *(med `440.85`)* | `6.19` |
| **KO Prose (Hash-Map)** | `sparkDash-KO` | **`343.42 tok/s`** *(med `338.85`)* | `3.24` | **`305.01 tok/s`** *(med `289.43`)* | `2.80` | **`296.95 tok/s`** *(med `268.93`)* | `2.72` |

---

### 3.3 Unified `4+2` 6-GPU Zero-Restart Multi-Request Scaling (`C = 1 .. 48`, Single Instance @ `1,026 MHz` Safe Clocks, `256` tok)

Measured on a **single unified `4+2` 6-GPU topology** (`4× V100 TP-EP-4 Target + 2× V100 Dual DFlash2-B16`, `1,026 MHz` full-VRAM safe clocks, Best-of-3 excluding warmup):

| Concurrent Streams (`Unified 4+2`) | `VTQ-5.1bpw` EN Structured Overlap / Steady (`tok/s`) | `VTQ-5.1bpw` `E[τ]` (`tok/win`) | `VTQ-5.1bpw` EN Code Steady (`tok/s`) | `VTQ-4.2bpw` EN Structured Overlap / Steady (`tok/s`) | `VTQ-4.2bpw` `E[τ]` (`tok/win`) | `VTQ-4.2bpw` EN Code Steady (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** *(`--slots 16 --rows 256` @ `1,026 MHz`)* | **`740.05`** / `740.05` | `8.63` | **`846.97`** *(`c16@1`: `745.61`)* | **`782.69`** / `782.69` | `8.93` | **`934.26`** |
| **`C = 2`** | **`852.34`** / `851.00` | `17.86` | `861.47` | **`904.53`** / `891.86` | `18.96` | **`918.36`** |
| **`C = 4`** | **`1,372.71`** / `1,314.87` | `36.14` | `1,177.38` | **`1,388.99`** / `1,341.15` | `37.01` | **`1,168.15`** |
| **`C = 8`** | **`1,806.10`** / `1,678.95` | `70.62` | `1,508.93` | **`1,863.87`** / `1,716.96` | `73.14` | **`1,527.71`** |
| **`C = 16`** | **`2,110.70`** *(med `2,020.15`)* / **`1,914.52`** | `142.88` | **`1,611.45`** | **`2,152.14`** *(med `2,149.49`)* / **`1,954.12`** | `141.24` | **`1,687.31`** |
| **`C = 32`** *(`--slots 32 --rows 320`)* | **`3,010.26`** *(med `3,002.47`)* / **`2,647.92`** | **`270.07`** | — | **`3,052.63`** *(med `3,026.77`)* / **`2,681.31`** | **`267.13`** | — |
| **`C = 48`** *(`--slots 48 --rows 512`)* | **`3,050.51`** *(med `3,044.95`)* / **`2,646.36`** | **`392.17`** | — | **`3,100.78`** *(med `3,094.50`)* / **`2,693.26`** | **`405.10`** | — |

- **Additional `C = 16` Unified `4+2` Benchmarks (`256` tok, Best-of-3)**:
  - **Korean (`sparkDash-KO` `structured_c16` / `code_c16`, `T=0.0` Default)**:
    - `VTQ-4.2bpw`: **`2,002.95 tok/s` Overlap** (`1,773.71` Steady, `E[τ]=144.56`) on KO Structured · **`1,581.57 tok/s` Steady** on KO Code.
    - `VTQ-5.1bpw`: **`1,938.66 tok/s` Overlap** (`1,728.11` Steady, `E[τ]=139.64`) on KO Structured · **`1,543.93 tok/s` Steady** on KO Code.
  - **100% Strict Lossless Multi-Request (`C = 16`, `--no-relax`, `sparkDash` EN Structured)**:
    - `VTQ-4.2bpw`: **`T=0.0` `1,661.87 tok/s` Overlap** (`1,512.72` Steady, `E[τ]=142.88`) · **`T=0.7` `1,566.00 tok/s` Overlap** (`1,409.04` Steady, `E[τ]=142.88`).
    - `VTQ-5.1bpw`: **`T=0.0` `1,549.42 tok/s` Overlap** (`1,433.58` Steady, `E[τ]=141.24`) · **`T=0.7` `1,526.68 tok/s` Overlap** (`1,396.04` Steady, `E[τ]=141.24`).
- **Optional `2× 3-GPU` Dual-Replica Comparison (`VTQ-5.1bpw`, `--stages "0,1;2,3" --parallel tp_ep --slots 8 --rows 64`)**:
  - `C=2: 1,247.28` · `C=4: 1,272.95` · `C=8: 1,754.40` · **`C=16: 2,356.96 tok/s` Steady (`2,473.94 tok/s` Overlap; `100% Lossless` `2,350.71` Steady / `2,473.94` Overlap; `code_c16` `1,808.35` Steady / `1,856.78` Overlap)**.

---

### 3.4 Pure Prefill Throughput (`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`, `H2D = 0 B`)

| Context Tokens | `VTQ-5.1bpw` Best-of-3 (`Median`) | `VTQ-5.1bpw` Elapsed | `VTQ-4.2bpw` Best-of-3 (`Median`) | `VTQ-4.2bpw` Elapsed | Host-to-Device Offload |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K` (`4,096` tokens)** | **`10,148.6 tok/s`** *(`9,652.0`)* | **`0.404 s`** | **`10,354.6 tok/s`** *(`10,093.6`)* | **`0.396 s`** | `0.00 GB` (`100% VRAM`) |
| **`16K` (`16,384` tokens)** | **`8,699.7 tok/s`** *(`8,560.6`)* | **`1.883 s`** | **`8,810.3 tok/s`** *(`8,401.2`)* | **`1.860 s`** | `0.00 GB` (`100% VRAM`) |
| **`32K` (`32,768` tokens)** | **`8,537.0 tok/s`** *(`8,533.3`)* | **`3.838 s`** | **`8,637.3 tok/s`** *(`8,623.5`)* | **`3.794 s`** | `0.00 GB` (`100% VRAM`) |

---

## 4. Exact Step-by-Step Reproduction Recipe / 완전 재현 레시피

### Step 1 — Build `VoltaXceed` & Download `VTQ-5.1bpw` / `VTQ-4.2bpw` + `DFlash2-B16`
```bash
# 1. Build VoltaXceed for sm_70 (Volta)
cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build-volta vx vx-prefill

# 2. Download Qwen4-35B-A3B-KO VTQ weights and the Block-16 DFlash2 drafter
./build-volta/vx pull karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw --dir ./models/VTQ-5.1bpw --yes
./build-volta/vx pull karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw --dir ./models/VTQ-4.2bpw --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/DFlash2-B16 --yes
```

### Step 2 — (Optional) Apply `volta-doctor` Per-Card Zero-SBE Safe Unlock
> Always probe your own cards' Zero-SBE HBM2 silicon limits first using [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor), and restore `200 W` + baseline clocks after benchmarking.

```bash
# Sprint power cap (300 W) + max application SM boost; restore 200 W after benchmarking
sudo nvidia-smi -i 0,1,2,3,4,5 -pl 300
sudo /usr/local/sbin/v100-app-clock max

# For full-VRAM unified multi-request serving (C=1..48) & vx-prefill, apply your 2-step-cushion full-VRAM table:
sudo /usr/local/sbin/v100-hbm-clock apply
```

### Step 3 — Reproduce `3,050.51 tok/s` (`VTQ-5.1bpw`) & `3,100.78 tok/s` (`VTQ-4.2bpw`) on a Single Unified `4+2` 6-GPU Instance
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
export VX_BUCKETS_POW2=1                         # Fast power-of-2 CUDA Graph capture up to R=512

# Unified 4+2 High-Concurrency C=48 (3,050.51 tok/s Overlap on VTQ-5.1bpw; pass VTQ-4.2bpw for 3,100.78 tok/s)
# Pass `--slots 32 --rows 320` for C=32 (3,010.26 tok/s on 5.1bpw; 3,052.63 tok/s on 4.2bpw)
# or `--slots 16 --rows 256` (without --opt-in pf_hi) for zero-restart C=1..16 serving!
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build-volta/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json@48 \
  --slots 48 --rows 512 --max-save 64 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c48_unified_4p2_vtq51.json
```

### Step 4 — Reproduce `1,002.26 tok/s` Single-Stream (`C = 1`) Peak & `10,148.6 tok/s` Pure Prefill (`VTQ-5.1bpw`)
```bash
# 1. C=1 Single-Stream Peak on VTQ-5.1bpw (omit VX_BUCKETS_POW2 and --opt-in pf_hi for 0-ULP C=1 trajectory)
unset VX_BUCKETS_POW2
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build-volta/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --n 1 --slots 1 --rows 16 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c1_1000tok_result.json
# Add `--no-relax` for 100% Strict Lossless mode, or `--temperature 0.7 --no-relax` for lossless sampling.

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
