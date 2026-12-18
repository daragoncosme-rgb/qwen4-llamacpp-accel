# How we got from 7.8 to 60+ tokens/s (≈200 on code) — and why each step works

Everything below was measured on a real desktop, one change at a time, with
[`scripts/bench/run-variants.ps1`](../scripts/bench/run-variants.ps1):
generation speed of a 300-token chat answer, plus prompt processing and generation with a ~9,000-token prompt
(C# source code). Context 38,928 tokens, KV cache q8_0, sampling temp 0.2.

Hardware: Intel i5-12400F, 32 GB DDR4-3200, Windows 10/11, NVIDIA RTX 3060 12 GB (PCIe 4.0 x16), and as second
card first an AMD RX 580 8 GB, later an NVIDIA GTX 1650 4 GB (PCIe 3.0 x4).

Model: **Qwen4-35B-A3B**, IQ2_S quant (`qwen4exp` architecture: 41 blocks + 1 MTP/nextn layer, 256 experts, 8 active,
~12.5 GB of weights in the main GGUF file plus a large Q8_0 lookup table that stays in system RAM).

---

## 1. Put every expert you can on the GPU (`-ncmoe`)

`-ncmoe N` (`--n-cpu-moe`) keeps the expert weights of the first N layers in system RAM. A MoE model with only
3B active parameters is limited by **memory bandwidth**, and DDR4 (~40 GB/s) is roughly ten times slower than
GDDR6. Our starting point kept 35 of 41 expert layers on the CPU:

| Setup (Vulkan, RTX 3060 + RX 580) | tok/s |
|---|---|
| `-ncmoe 35` (start) | 7.8 |
| `-ncmoe 0` | 11.1 |

`-ngl 99` alone does **not** move the experts: `-ncmoe` decides where the experts live.

## 2. The fastest card first, and give it most of the model (`-dev`, `-ts`)

With layer split (`-sm layer`) the GPUs work **one after another** for every token, never at the same time.
Each layer runs at the speed of the card that holds it, so the slow card should hold as little as possible.
`-dev` sets the order (the first device also gets the output layer), `-ts` the share:

| Vulkan: 3060 first (`-dev Vulkan1,Vulkan0`), RX 580 second | tok/s |
|---|---|
| `-ts 60,40` | 9.7 |
| `-ts 70,30` | 12.7 |
| `-ts 80,20` | 13.5 |
| `-ts 85,15` | 14.3 |
| `-ts 90,10` | 16.7 |
| `-ts 95,5` | does not fit in 12 GB |

Two GPUs give you more memory, **not** more speed per token. This also answers "two RTX 3060 or one bigger
card?": for a single user, one card with more bandwidth that holds the whole model wins.

## 3. Shorter MTP drafts (`--spec-draft-n-max`)

Qwen4 ships its own MTP (multi-token prediction) head, used with `--spec-type draft-mtp`. Each draft token that
is rejected wastes a verification row. With chat text the acceptance per position is ~40-45 %, so short drafts win:

| `-ts 90,10`, Vulkan | n-max 4 | n-max 3 | n-max 2 |
|---|---|---|---|
| tok/s | 16.7 | 18.1 | **18.8** |

AMRF (`--spec-draft-adaptive`, patch 2) adjusts the depth automatically between `--spec-draft-adaptive-n-min`
and `--spec-draft-n-max`; a low `n-max` is still the best ceiling for chat.

**Beware of benchmarks with repetitive prompts**: a prompt like "count from 1 to 500" gives 90 %+ draft
acceptance and wildly optimistic numbers (we saw 26 tok/s in a benchmark vs 6 tok/s in real chat). All numbers
here use a real chat request.

## 4. CUDA instead of Vulkan on NVIDIA

Same patches, same model, same RTX 3060 — only the backend changes:

| RTX 3060, context 38,928 | tok/s | prompt tok/s |
|---|---|---|
| Vulkan, best two-GPU setup (with RX 580) | 18.8 | 327 |
| **CUDA, RTX 3060 alone**, `-ncmoe 6`, no MTP | **51.8** | 1081 |

CUDA's MoE and quantized matmul kernels are far faster on NVIDIA than Vulkan's, and with CUDA the 3060 alone
(12 GB, a few expert layers in RAM) beats both cards together on Vulkan by almost 3×.

## 5. The MTP head on a second, small GPU (`--device-draft`)

The MTP draft context needs its own KV cache and compute buffers. Moving it to a small second card
(`--device-draft CUDA1`, a 4 GB GTX 1650) frees VRAM on the main card and lets the draft run there:

| RTX 3060 (CUDA), context 38,928, `-ub 512` | tok/s | prompt tok/s | tok/s with a 9k prompt |
|---|---|---|---|
| `-ncmoe 8`, no MTP | 49.5 | 446 | 46.1 |
| `-ncmoe 6`, no MTP | 51.8 | 1081 | 51.3 |
| `-ncmoe 8`, MTP on the 3060 (`--device-draft CUDA0`) | 48.3 | 972 | 56.3 |
| `-ncmoe 8`, MTP on the GTX 1650 (`--device-draft CUDA1`) | 53.5 | 954 | 60.8 |
| `-ncmoe 7`, MTP on the GTX 1650, AMRF on | 56.1 | 1003 | 61.5 |
| **`-ncmoe 7`, MTP on the GTX 1650, n-max 2, AMRF off** | **59.4** | **984** | **62.2** |
| `-ncmoe 7`, MTP on the GTX 1650, n-max 3 | 51.1 | 990 | 54.3 |
| `-ncmoe 6`, MTP on the GTX 1650 | MTP context does not fit (needs ~135 MB more) | | |

With a draft of only 2 tokens there is little for AMRF to adapt, and its bookkeeping costs more than it saves:
turn it off for `n-max 2`; keep it for longer drafts (code, structured output), where acceptance varies a lot.

### Which second card for the MTP head, and why not split the model

| RTX 3060 by CUDA + second card | tok/s | tok/s with a 9k prompt |
|---|---|---|
| MTP head on a GTX 1650 (CUDA) | **59.4** | **62.2** |
| MTP head on an RX 580 (Vulkan, same process, CUDA + Vulkan build) | 54.2 | 57.7 |
| Model layers 95 % on the 3060 / 5 % on the RX 580 | 21.9 | 21.3 |
| Model layers 90 % / 10 % | 17.6 | 17.0 |

Moving even 5 % of the layers to a second card more than halves the speed: every token has to cross PCIe twice and
wait for the slower card. Keep the whole model (minus a few expert layers in RAM) on the fast card and give the
second card only the MTP draft.

## 6. Smaller micro-batch to fit more in VRAM (`-ub`)

`-ub 2048` reserves ~650 MB of compute buffers on the main GPU. With `-ub 512 -b 2048` the prompt speed is still
~1000 tok/s on CUDA and that memory goes to experts instead.

## 7. Two GPUs that alternate in every layer: remove the host waits (patches 0022–0024)

Our daily setup now keeps the experts of a few early layers on the GTX 1650 instead of in system RAM, with
`--override-tensor "blk\.[0-9]\.ffn_.*_exps\.=CUDA1"` (`--device CUDA0,CUDA1 -ts 1,0`, MTP head as before,
context 62,000, KV q8_0, `--backend-sampling`). The graph then crosses from one GPU to the other in every one of
those layers, and upstream made the CPU wait at every crossing:

* the scheduler only used events with pipeline parallelism, so without it the host called
  `ggml_backend_synchronize` before copying the inputs of each split (**0022**);
* with two different consumer cards on Windows there is no peer access, and `cudaMemcpyPeerAsync` blocks the host
  until the source GPU has finished all its queued work (**0024**);
* an inactive DRY/XTC/typical sampler cut the GPU sampling chain short, so top-k/top-p/min-p/temp ran on the CPU
  (**0023**, matters with `--backend-sampling`).

| Same model and setup, generation of a chat answer | tok/s |
|---|---|
| llama.cpp b13190 + patches 0001–0021 | 64.0 |
| **b13190 + patches 0001–0024** | **65.7** (second run: 65.4) |
| llama.cpp b13388 + the same patches | 62.7 |

A small gain (+2.7 %), but free: the GPUs no longer wait for the CPU between layers. Newer upstream (b13388) was
slower here, so the base stays b13190.

## 8. Code generation: MTP nearly triples the speed

With `--spec-type draft-mtp --spec-draft-n-max 2` every step verifies the normal token plus up to 2 drafted
ones. On chat text the drafts are often wrong (~40–45 % per position, section 3), but **source code is very
predictable** (indentation, brackets, repeated identifiers, boilerplate), so almost every draft is accepted and each
step yields ~3 tokens:

| What the model is writing (same server, same settings) | tok/s |
|---|---|
| Chat text / reasoning (Spanish, English) | ~60–65 |
| **Source code** (observed live in December 2026 while an agent wrote a game) | **~200** |

The ~200 tok/s was read from the live speed shown during generation, not from a benchmark run, so it depends on
the code being written.

**Forecast (not measured yet):** a longer draft for code. With `--spec-draft-n-max 4` a step can yield up to
5 tokens; with ~85 % acceptance per position on code the expected yield is ~3.7 tokens per step
(1 + 0.85 + 0.85² + 0.85³ + 0.85⁴), and each step costs a little more (longer verification batch). We estimate
**~250 tok/s on code** with n-max 3–4, keeping AMRF (`--spec-draft-adaptive`) on so the depth falls back to 1–2 on
chat text, where section 3 showed that n-max 3 is slower. To be confirmed with
[`run-variants.ps1`](../scripts/bench/run-variants.ps1) and a code-writing prompt.

## Pitfalls we hit (and how to fix them)

* **Windows: second NVIDIA card shows error code 31 (`CM_PROB_FAILED_ADD`) after installing the CUDA Toolkit.**
  The toolkit installed a newer display driver for the card that was present; the other card kept the old
  driver package. Windows cannot run two versions of the NVIDIA kernel driver. Fix (admin PowerShell): list the
  packages with `pnputil /enum-drivers /class Display`, remove the old NVIDIA ones with
  `pnputil /delete-driver oemNN.inf /uninstall /force`, then `pnputil /scan-devices`. Both cards then use the
  same driver (no reboot needed in our case).
* **A CUDA + Vulkan build sees every NVIDIA card twice** (once per backend). Hide Vulkan with
  `GGML_VK_VISIBLE_DEVICES=none` (any non-numeric value works; an empty value is dropped by Windows), or list
  only the AMD/Intel indices you want, e.g. `GGML_VK_VISIBLE_DEVICES=1`.
* **Quantized KV cache requires flash attention**: `-ctk q8_0 -ctv q8_0` fails with `-fa off`.
* **`failed to create MTP context` / `cudaMalloc failed: out of memory`**: the MTP context is created after the
  main one. Free ~150 MB: one more `-ncmoe` layer, a smaller `-ub`, or `--device-draft` on another card.
* **PCIe risers / x1 slots**: a flaky riser gave us a WHEA uncorrectable error (BSOD 0x124) while loading the
  model. If a card is on a riser, try forcing that port to PCIe Gen1/Gen2 in the BIOS.
* **`ggml-cuda.cu:117: CUDA error` at warm-up on a GTX 1650 (sm_75)**: the real message, visible with `llama-bench`
  (whose logging is synchronous), was `no kernel image is available for execution on the device`. We had first built
  for sm_86 only and then added sm_75 to the same build directory: Visual Studio did not recompile the existing CUDA
  objects. Wipe the build directory when changing `CMAKE_CUDA_ARCHITECTURES`.
* **llama-server hides the real CUDA error** (its log is asynchronous and the process aborts first). Reproduce with
  `llama-bench` to see the message.
* **Mining risers powered by a separate PSU need a common ground.** With the riser on its own PSU and only the USB
  cable as ground, the card never appeared on the PCIe bus (and a GPU was burned earlier for the same reason).
  Power the riser from the main PSU, or tie the grounds of both PSUs with a thick wire before powering on.
* **UPS**: two GPUs loading a model draw a large spike; our UPS could not handle it and cut the power.
