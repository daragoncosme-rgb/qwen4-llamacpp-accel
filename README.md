# qwen4-llamacpp-accel

**Run Qwen4-35B-A3B fast on consumer GPUs with llama.cpp — CUDA and Vulkan, Windows and Linux.**

From **7.8 tokens/s to 59 tokens/s** on a single RTX 3060 12 GB (plus an old GTX 1650 for the MTP head), measured
on real chat requests, not synthetic prompts.

This repository contains:

* **17 patches for llama.cpp** (base: master of 22 December 2026, `feee865c`) that speed up MTP speculative decoding, remove
  host waits when two GPUs alternate layer by layer, keep the server generating while it encodes images, and add profiling and
  weight-prefetch tools ([docs/PATCHES.md](docs/PATCHES.md));
* **scripts** to fetch llama.cpp, apply the patches and build it for **CUDA**, **Vulkan** or **CUDA + Vulkan** on
  Windows and Linux ([scripts/](scripts));
* **a dual engine for Windows**: one `llama-server.exe` that starts llama.cpp or [Strata](https://github.com/Niko1221/Strata) with the same
  command line and the same API ([docs/DUAL-ENGINE.md](docs/DUAL-ENGINE.md));
* **a faster NemoChonk engine**: 7 patches for Strata, with all the measurements ([nemochonk/](nemochonk));
* **the tuning guide**: every setting we changed, why it matters and what it gave, with the measurements
  ([docs/TUNING.md](docs/TUNING.md));
* **benchmark scripts** for one chat and for several agents at once, and a tool that chooses which MoE layers to keep in RAM
  ([scripts/bench](scripts/bench)).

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

### Update (25 December 2026): NemoChonk-Nano-95B on the same RTX 3060

A 95B model on a 12 GB card, with 245,760 tokens of context: seven patches for the NemoChonk engine of [Strata](https://github.com/Niko1221/Strata).
Median of 5 passes, KV q8_0:

| | tok/s |
|---|---|
| The model loads (patch 1) | 34.9 |
| + IQ1_S experts on the SIMD kernel | 47.2 |
| + aligned loads | 49.7 |
| **+ MTP drafter on a GTX 1650** | **53.9** |

With the context full (245,000 tokens, no MTP) it still generates at 45 tok/s. Measured with the engine's own commands; the chat server is not tested yet.
Patches, scripts, logs and what did not work: [nemochonk/](nemochonk).

### Update (23 December 2026): two engines behind one `llama-server.exe`

[Strata](https://github.com/Niko1221/Strata) is an MIT engine written for this model, and it is faster than our patched llama.cpp on this PC.
The [dual engine](docs/DUAL-ENGINE.md) starts either of them from a normal `llama-server` command line and answers in llama.cpp's format, so
existing programs keep working. Same model file, same tasks, 230K of context in total, single runs:

| | llama.cpp + our patches | Strata, through the dual engine |
|---|---|---|
| 1 agent, new code | 63–70 tok/s | **213 tok/s** |
| 1 agent, editing a large file | 166 tok/s | **203 tok/s** |
| 4 agents, new code, total | 77–83 tok/s | **115 tok/s** |
| 4 agents, editing, total | 94 tok/s | **117 tok/s** |
| Prompts | 530–1,100 tok/s | **1,250–2,260 tok/s** (188K tokens: 1,902) |

The 213 tok/s come from answers that repeat much of the prompt; another run of that task gave 136. llama.cpp is still needed for other models and for
what Strata does not do ([limits](docs/DUAL-ENGINE.md#limits)).

### Update (22 December 2026): four agents at once, 230K context, image projector loaded

Same PC plus a GTX 1650 and a GTX 1050 Ti; agents writing code; prompt processing included in the total.

| Setup | per agent tok/s | total tok/s |
|---|---|---|
| Experts split over the three GPUs, MTP 3 (previous profile) | 14.3 | 44.2 |
| First 22 layers in RAM + MoE cache | 19.4 | 63.0 |
| **24 layers chosen by their quant types + MoE cache, no MTP** | **27.8** | **82.9** |

* **Choose the cached layers by quant type.** Quants that mix types per layer split llama.cpp's MoE cache in small groups, and the
  layers of a group that is too small are silently computed on the CPU. [`moe-groups.py`](scripts/bench/moe-groups.py) finds the right ones
  ([why](docs/TUNING.md#9-the-moe-cache-with-a-mixed-quant-choose-the-layers-by-their-types)).
* **One agent editing a file: 210 tok/s** (answers of up to 249) with 62K of context, 166 tok/s with 230K. The key is `--spec-default` / n-gram drafts, not
  the MTP head ([measurements](docs/TUNING.md#8-code-200-tokenss-when-the-model-edits-existing-files)). Writing new code: 64–74 tok/s.
* **Four agents editing files:** `--spec-default` raises the total from 81 to 94 tok/s.
* **Images no longer stop the other agents** (patches 0025–0026): 3.5 → 69 tok/s for the others while a 1080p image is encoded.
* Measured on llama.cpp b13583 and on `726e6340` + patches 0025–0029. The current base with all 17 patches runs
  at the same speed: 79.8–82.5 total with four agents
  ([comparison](docs/TUNING.md#the-current-base-of-this-repository)).

### Update (16–18 December 2026)

* **Patches 0022–0024** (no host waits between two GPUs that alternate in every layer): **64.0 → 65.7 tok/s**
  (second run 65.4) on our current two-GPU setup (some expert layers on the GTX 1650 with `--override-tensor`,
  MTP n-max 2). The same patches on the newer llama.cpp b13388 gave 62.7 tok/s.

The step-by-step story (and why each change works) is in [docs/TUNING.md](docs/TUNING.md).

---

## Quick start — Windows

Requirements: Git, CMake ≥ 3.24, Visual Studio 2022 with "Desktop development with C++", and
the **CUDA Toolkit 12.x/13.x** (NVIDIA) and/or the **LunarG Vulkan SDK** (any GPU).

```powershell
git clone https://github.com/daragoncosme-rgb/qwen4-llamacpp-accel.git
cd qwen4-llamacpp-accel
.\scripts\windows\prepare.ps1                              # clones llama.cpp and applies the patches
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
| `GGML_CUDA_NO_BATCH_PIN=1` | 0026: saves prompts without pinning memory; set it when the image projector is on a second NVIDIA card |
| `LLAMA_MTMD_ENCODE_SYNC=1` | turns off 0025 (images encoded without blocking the other requests) |
| `LLAMA_SAMPLER_NO_PREFILTER=1`, `LLAMA_SAMPLING_ALL_CHAINS=1`, `LLAMA_SAMPLING_NO_BATCH_TOP_K=1` | turn off 0027, 0028 and 0029 (cheaper sampling) |

Details in [docs/PATCHES.md](docs/PATCHES.md). Without these options the patched build behaves like upstream,
except for 0001, 0022–0025 and 0027–0029, which are on by default; they change how the work is done, not the computation of the
model.

## Known issues

* **GTX 16xx / RTX 20xx (sm_75) next to an RTX 30xx**: build with `-CudaArch "75;86"`. If you change the
  architecture list, wipe the build directory (the scripts do it for you): Visual Studio keeps the old CUDA
  objects and the older card then fails with `no kernel image is available for execution on the device`.
* **Do not split the layers of the model across GPUs for speed** — it is much slower than keeping the model on the
  fast card with a few expert layers in RAM (see [docs/TUNING.md](docs/TUNING.md)).
* Patch 0021 (`--prefetch-weights`) was rebased twice since it was written and has not been re-validated on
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

For several agents at once (Python 3, no packages needed):

```
python scripts/bench/run-agents.py --exe bin-cuda/llama-server.exe --source some-source-file.cs --agents 4 \
  --base "-m qwen4.gguf -ngl 99 -c 230000 -fa on -ctk q8_0 -ctv q8_0" --variants scripts/bench/agents-example.txt
```

Add `--edit` to measure the editing of large files, or `--images` for images.

## Credits and license

* [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors (MIT).
* [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT): the second engine of the dual engine. Not included here.
* Patches, dual engine, scripts and documentation: **Claude (Anthropic)**, directed and tested by **David Aragón Cosme**.
* License: MIT (see [LICENSE](LICENSE)).
