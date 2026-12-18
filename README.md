# qwen4-llamacpp-accel

**Run Qwen4-35B-A3B fast on consumer GPUs with llama.cpp — CUDA and Vulkan, Windows and Linux.**

From **7.8 tokens/s to 59 tokens/s** on a single RTX 3060 12 GB (plus an old GTX 1650 for the MTP head), measured
on real chat requests, not synthetic prompts.

This repository contains:

* **12 patches for llama.cpp** (base tag `b13190`) that speed up MTP speculative decoding, remove host waits when
  two GPUs alternate layer by layer, and add profiling and weight-prefetch tools — output text unchanged
  ([docs/PATCHES.md](docs/PATCHES.md));
* **scripts** to fetch llama.cpp, apply the patches and build it for **CUDA**, **Vulkan** or **CUDA + Vulkan** on
  Windows and Linux ([scripts/](scripts));
* **the tuning guide**: every setting we changed, why it matters and what it gave, with the measurements
  ([docs/TUNING.md](docs/TUNING.md));
* a **benchmark script** that measures real chat speed for a list of variants ([scripts/bench](scripts/bench)).

> Made by **Claude** (Anthropic's AI), directed by **David Aragón Cosme**, who owned the hardware, chose the goals
> and tested everything on his machine. The work was done live on his PC over a few days in December 2026.

---

## Results (RTX 3060 12 GB, i5-12400F, 32 GB DDR4)

Real chat request: generation of a 300-token answer; "long" = a 9,161-token prompt (source code) + answer.
Context 38,928 tokens, KV cache q8_0.

| Setup | Backend | gen tok/s | prompt tok/s | gen tok/s (long) |
|---|---|---|---|---|
| Starting point: 35 expert layers in RAM, `-ts 50,50` with an RX 580 | Vulkan | 7.8 | 76 | 7.9 |
| All experts on GPU, RTX 3060 first, `-ts 90,10`, MTP n-max 2 | Vulkan | 18.8 | 327 | 18.9 |
| RTX 3060 alone, `-ncmoe 6`, no MTP | CUDA | 51.8 | 1081 | 51.3 |
| **RTX 3060 + MTP head on a GTX 1650**, `-ncmoe 7`, n-max 2 | **CUDA** | **59.4** | **984** | **62.2** |

### Update (16–18 December 2026)

* **Patches 0022–0024** (no host waits between two GPUs that alternate in every layer): **64.0 → 65.7 tok/s**
  (second run 65.4) on our current two-GPU setup (some expert layers on the GTX 1650 with `--override-tensor`,
  MTP n-max 2). The same patches on the newer llama.cpp b13388 gave 62.7 tok/s, so we stay on b13190.
* **Code generation**: while the model writes source code we see **~200 tok/s** live with the same setup. MTP drafts
  2 tokens and nearly all of them are accepted on code, so each step yields ~3 tokens (3 × ~65). We **forecast
  ~250 tok/s** for code with `--spec-draft-n-max 3`/`4` — not measured yet; for normal chat n-max 2 stays the
  best. Details in [docs/TUNING.md](docs/TUNING.md#8-code-generation-mtp-nearly-triples-the-speed).

The step-by-step story (and why each change works) is in [docs/TUNING.md](docs/TUNING.md).

---

## Quick start — Windows

Requirements: Git, CMake ≥ 3.24, Visual Studio 2022 with "Desktop development with C++", and
the **CUDA Toolkit 12.x/13.x** (NVIDIA) and/or the **LunarG Vulkan SDK** (any GPU).

```powershell
git clone https://github.com/daragoncosme-rgb/qwen4-llamacpp-accel.git
cd qwen4-llamacpp-accel
.\scripts\windows\prepare.ps1                              # clones llama.cpp b13190 and applies the patches
.\scripts\windows\build.ps1 -Backend cuda -CudaArch "86"   # RTX 30xx; use "75;86" to add GTX 16xx / RTX 20xx
```

Then run (adjust the model path):

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
.\bin-cuda\llama-server.exe -m D:\models\Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf `
  -ngl 99 -ncmoe 7 -c 38928 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -t 6 --jinja `
  -dev CUDA0 `
  --spec-type draft-mtp --spec-draft-n-max 2 --device-draft CUDA1 -ctkd q4_0 -ctvd q4_0 `
  --temp 0.2 --top-p 0.95 --top-k 40 --min-p 0.05 --port 8080
```

* One NVIDIA card only? Drop `--device-draft CUDA1` (the MTP head then runs on the same card) and raise
  `-ncmoe` by one or two if the MTP context does not fit.
* Less VRAM (8 GB)? Raise `-ncmoe` until it loads (each step moves one layer of experts to RAM).
* AMD / Intel GPU? Build with `-Backend vulkan` and use `-dev Vulkan0` / `--device-draft Vulkan0` (see the Vulkan
  section of [docs/TUNING.md](docs/TUNING.md)).

## Quick start — Linux

```bash
git clone https://github.com/daragoncosme-rgb/qwen4-llamacpp-accel.git && cd qwen4-llamacpp-accel
./scripts/linux/prepare.sh
CUDA_ARCH=86 ./scripts/linux/build.sh cuda        # or: ./scripts/linux/build.sh vulkan
./llama.cpp/build-cuda/bin/llama-server -m ~/models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf \
  -ngl 99 -ncmoe 7 -c 38928 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja -dev CUDA0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --device-draft CUDA0 -ctkd q4_0 -ctvd q4_0 --port 8080
```

## The model

Any GGUF of **Qwen4-35B-A3B** works (architecture `qwen4exp`, supported upstream since llama.cpp mid-November 2026).
We used a 2-bit IQ2_S quantization split in two files: the main file (~12.5 GB) holds the transformer and the MTP
layer; the second file is a large Q8_0 lookup tensor that stays in system RAM (it does not need GPU memory).
Model weights are **not** included in this repository; download them from the publisher of your choice and
respect the model's license.

## What the patches add (all optional)

| Option | Effect |
|---|---|
| `--spec-draft-adaptive` | AMRF: adapts the MTP draft depth to the live acceptance rate |
| `--spec-draft-vocab N`, `--spec-draft-vocab-file F`, `--spec-draft-vocab-dyn N` | MTP drafts with a reduced vocabulary (cheaper LM head), same output |
| `--spec-draft-profile` | timers of the MTP pipeline (analysis only) |
| `GGML_SCHED_PROFILE=1/2` | per-backend split / copy / compute profile (analysis only) |
| `--prefetch-weights`, `--prefetch-weights-min-batch N` | experimental: upload the next split's RAM weights while computing |
| `GGML_SCHED_SYNC=1` | turns off 0022 (scheduler events without pipeline parallelism) |
| `GGML_CUDA_NO_STAGED_COPY=1` | turns off 0024 (staged GPU↔GPU copies without P2P) |

Details in [docs/PATCHES.md](docs/PATCHES.md). Without these options the patched build behaves like upstream b13190,
except for 0022–0024, which only change how the work is queued (same output; each can be turned off with its
environment variable).

## Known issues

* **GTX 16xx / RTX 20xx (sm_75) next to an RTX 30xx**: build with `-CudaArch "75;86"`. If you change the
  architecture list, wipe the build directory (the scripts do it for you): Visual Studio keeps the old CUDA
  objects and the older card then fails with `no kernel image is available for execution on the device`.
* **Do not split the layers of the model across GPUs for speed** — it is much slower than keeping the model on the
  fast card with a few expert layers in RAM (see [docs/TUNING.md](docs/TUNING.md)).
* Patch 0021 (`--prefetch-weights`) was rebased onto b13190's new scheduler API and is not yet re-validated on
  real GPUs: treat it as experimental.
* Windows + CUDA Toolkit install can leave two NVIDIA driver versions on a two-GPU system (device error code 31) —
  see "Pitfalls" in [docs/TUNING.md](docs/TUNING.md) for the fix.

## Benchmarking your own setup

```powershell
.\scripts\bench\run-variants.ps1 -Exe .\bin-cuda\llama-server.exe -Model D:\models\qwen4.gguf `
  -Variants .\scripts\bench\variants-example.txt -LongPromptFile .\some-source-file.cs
```

Each line of the variants file is `name | changed arguments`; results go to `results.jsonl`. Already measured
variants are skipped, so you can add lines and re-run.

## Credits and license

* [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors (MIT).
* Patches, scripts and documentation: **Claude (Anthropic)**, directed and tested by **David Aragón Cosme**.
* License: MIT (see [LICENSE](LICENSE)).
