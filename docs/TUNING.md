# How we got from 7.8 to 60+ tokens/s (200+ when editing code), and to four agents at once — and why each step works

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
slower here, so the base stayed b13190 until 22 December. (It turned out later that experts computed on the CPU hide or
exaggerate the differences between engines: see section 9.)

## 8. Code: 200+ tokens/s when the model edits existing files

While an agent works on a real project we see 200–250 tok/s on the live counter. An earlier version of this page credited the MTP head. **That was
wrong**: with 2 draft tokens a step yields at most 3 tokens, which cannot reach that speed here. What does it is **`--spec-default`**, the n-gram
drafts of llama.cpp: when the model writes again something that is already in the context (a file it is editing), it proposes the
next 48–64 tokens at once and the GPU verifies them in a single batch.

Measured with [`run-agents.py`](../scripts/bench/run-agents.py), one agent, `feee865c` + 17 patches. "Edit" = return a 28,000-character file with one small
change (`--edit`, 2,500 tokens). "New code" = the normal mode (tests, refactors, comments; 3 answers, median and maximum). "Wall" includes reading the prompt.

| One agent | edit: tok/s | edit: wall | new code: tok/s (max) | new code: wall |
|---|---|---|---|---|
| **62K context, experts of layers 0–9 on the GTX 1650, MTP 2 + `--spec-default`** | **210** | 26.3 s | **73.7** (249) | 26.7 s |
| the same without MTP | 209 | 25.9 s | 55.7 (239) | 30.7 s |
| the same, n-gram drafts of 14 instead of 64, no MTP | 141 | 31.6 s | 56.3 (149) | 31.9 s |
| 230K context, MoE cache (section 9), no drafts | 64 | 47.5 s | – | – |
| 230K, MTP 2 | 77 | 43.1 s | 61.5 (74) | 31.9 s |
| 230K, `--spec-default` | 141 | 25.0 s | – | – |
| 230K, MTP 2 + `--spec-default` | 139 | 28.5 s | 67.9 (154) | 27.6 s |
| 230K, MTP 2 + n-gram drafts of 14 | 161 / 161 | 26.0 / 26.1 s | 69.7 / 69.3 (145) | 27.2 / 27.2 s |
| **230K, n-gram drafts of 14, no MTP** | **166 / 165** | **22.4 / 22.6 s** | 64.0 / 63.7 (158) | **25.4 / 25.4 s** |

* **Keep `--spec-default` (or an n-gram draft) on for coding with one agent.** It also helped with new code (61.5 → 67.9 tok/s at 230K), which always repeats something.
* With the experts on the GPUs, long drafts win. With the MoE cache, **short ones** do: batches of more than 32 tokens do not use the cache and have
  to bring the experts through PCIe. `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 14` was the best of
  7, 14, 30 and 64 (7 and 30 measured with MTP 2: 138 and 144); matching 12 tokens instead of 24 was worse (122).
* The MTP head helps with new code and hardly at all with edits, and it makes reading the prompt slower.
* The table without a second value is a single run, and a download was running on the PC.

---

# Part 2 — several agents at once, 230K context, images (22 December 2026)

Goal: four coding agents working at the same time on one PC, with a 230,000-token context shared by the slots and the
image projector (mmproj) loaded. Same RTX 3060 12 GB, with a GTX 1650 4 GB (PCIe 3.0 x4) and a GTX 1050 Ti 4 GB (PCIe 3.0 x2).

How it was measured: [`run-agents.py`](../scripts/bench/run-agents.py) is the cleaned-up version of the script we used. N clients
at once, three turns each, a context that grows with source code, greedy sampling. "Per agent" is the median speed of the
answers; "total" is all the generated tokens divided by the wall time, prompt processing included. Unless a table says otherwise the
engine is llama.cpp b13583 or `726e6340` (both of December 2026), and most rows are **a single run**: differences of 2–3 % mean nothing.

Common arguments: `-ngl 99 -c 230000 -t 6 -tb 12 -fit off --load-mode none -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 --backend-sampling`.

## 9. The MoE cache with a mixed quant: choose the layers by their types

With `--moe-cache-mib N` llama.cpp keeps the experts of some layers in system RAM and a cache of the ones in use on the GPU. The usual
way to choose those layers is "the first N". With a quant that **mixes types per layer** (ours is a GSQ-RCO IQ2_S; "dynamic" quants do
the same) that is a trap:

* the cache has one group of slots **per layout**: only layers whose expert tensors have the same types and sizes share slots;
* a group is only used when `slots >= parallel * (1 + draft depth) * experts per token`. For 4 agents that is 32 slots without MTP
  and 96 with 2 draft tokens;
* when a group is too small, its layers are not cached at all: **their experts are computed on the CPU**, without any warning.

Layers 0–21 of our file have 13 different layouts, and many groups got only 29 slots. The CPU computed experts for 27 s of a
115 s run (38 s of 128 s with MTP). Choosing layers that share a layout cut that to 0.15 s.

| 4 agents writing code, 230K context, mmproj loaded | per agent tok/s | total tok/s |
|---|---|---|
| Experts split over the three GPUs + MTP 3 (our previous daily profile) | 14.3 | 44.2 |
| Layers 0–21 in RAM, cache 600 MiB | 19.4 / 19.7 | 63.0 / 62.6 |
| 21 layers of the same layouts, cache 500 MiB | 24.0 / 23.7 | 74.7 / 73.7 |
| **24 layers of the 5 largest groups, cache 1400 MiB** | **27.8** | **82.9** |
| 30 layers, cache 2950 MiB | 27.6 | 80.9 |
| all the layers, cache 5200 MiB | 27.6 | 78.8 |

**+88 % total speed** over the starting profile, on the same hardware. With mixed text and code the gain is similar: 28.9–29.8 → 52.6 total.

[`moe-groups.py`](../scripts/bench/moe-groups.py) reads the header of a GGUF, lists the groups, tells which layers would end up on the
CPU and prints the `--override-tensor` argument:

```
python scripts/bench/moe-groups.py model-00001-of-00002.gguf --parallel 4 --cache-mib 600 --layers 0-21   # check a choice
python scripts/bench/moe-groups.py model-00001-of-00002.gguf --parallel 4 --cache-mib 1400 --groups 5     # propose one
```

The slot counts are an estimate that ignores alignment (it was right to within a slot or so against the server log).
**The layer list depends on the file**: do not copy ours to another quant.

The winning setup pins 5.7 GiB of system RAM (`--load-mode none`) and leaves ~0.5 GB free on the 3060.

## 10. Slow cards should not compute experts

Every token waits for every layer, so a layer on a slow card delays all the agents. Filling the memory of the second and third card
looked reasonable and was always slower than the cache:

| 4 agents, mixed text and code | per agent tok/s | total tok/s |
|---|---|---|
| Experts split over the three GPUs | 11.8–12.0 | 28.9–29.8 |
| 13 layers on the GTX 1650 (full) + MTP | 10.2 | 26.6 |
| 9 layers on the GTX 1650, the rest cached on the 3060 | 16.1–16.2 | 38.8–39.3 |
| Layers 0–21 in RAM, cached on the 3060 | 16.1 | 46.0 |
| `--moe-cache-fit` (automatic choice) | 14.0 | 31.0 |
| **24 grouped layers in RAM, cached on the 3060** | **20.9** | **52.6** |

What the small cards are good for: the image projector and, with a single agent, the MTP head.

## 11. MTP: on for one agent, off for four

A draft token multiplies the rows of each step (and the slots that the cache needs). With one agent the GPU has room for them; with four
it is already busy.

| 24 grouped layers, cache 1400 MiB, 4 agents, code | per agent tok/s | total tok/s |
|---|---|---|
| **no MTP** | **27.8** | **82.9** |
| MTP, 1 draft token | 21.5 | 66.1 |
| MTP, 2 | 17.9 | 57.8 |
| MTP, 3 | 16.3 | 51.7 |

| 1 agent, code | tok/s |
|---|---|
| Previous daily profile: GPU split, MTP, only 62K of context | 65.6 |
| 21 grouped layers, 230K: no MTP / MTP 1 / MTP 2 | 61.0 / 66.0 / 61.9 |
| **24 grouped layers, 230K, MTP 2 on the GTX 1650** | **69.0** (b13583), **71.5** (`726e6340` + patches 0025–0029) |

When the MTP head is inside the model file, `--device-draft` is **ignored**: the head stays where the target model puts it. To run it on
another card, pass a separate GGUF of the head with `-md` and send the built-in block to RAM (`blk\.40\..*=CPU` for this model).

These tables were measured without n-gram drafts, except the 62K profile, and with short files. **For editing files, n-gram drafts change the picture: see
[section 8](#8-code-200-tokenss-when-the-model-edits-existing-files).** With four agents (230K, no MTP; one run each):

| 4 agents, total tok/s | edit | new code |
|---|---|---|
| no drafts | 80.6 | 77.0 |
| **`--spec-default`** | **94.1** | 74.0 |
| n-gram drafts of 14 | 92.5 | 74.4 |
| MTP 2 + `--spec-default` | 77.4 | – |

So `--spec-default` is worth it when the agents mostly edit (+17 %), and costs ~4 % when everything they write is new.

Other draft models we tried with one agent: a DFlash draft for Qwen4 gave 42.4 tok/s with 3 tokens and ~36 with 5 (with four
agents 9.1–9.9 per agent), and a DFlash draft made for Qwen3.6 had 0 % acceptance on Qwen4. `--spec-default` (n-gram drafts) on top of
MTP 2 raised the total of four agents from 52.9 to 66.7 on code full of repetitions, still below no drafts at all (74.7 there).

## 12. Images without stopping the other agents (patches 0025 and 0026)

The server encoded images inside its main loop. A 1920x1080 image takes ~22 s on a GTX 1650, and during that time **no agent got a token**.

| Two agents generating while a third request sends a 1920x1080 image | tok/s of the other two |
|---|---|
| upstream | 3.5 |
| patches 0025 + 0026 (`GGML_CUDA_NO_BATCH_PIN=1`) | 69.2–69.7 |
| the same with the setup of section 9 | 82.2 |

With a 3840x2160 image: 87.2; with three images: 86.5. The image itself is not faster (26.5–29.5 s from request to answer). 0025 alone was not
enough: saving a prompt to the prompt cache pinned host memory, which waits for all the GPUs, the one busy with the image included.

Where to run the projector (one 1920x1080 image): CPU 54.8 s, GTX 1650 27.1 s, GTX 1050 Ti 21.7 s. If small text in the image does not matter,
`--image-max-tokens 1024` cut the GTX 1650 to 11.1 s.

## 13. The profiles

Engine: this repository. Environment: `GGML_CUDA_NO_BATCH_PIN=1`. The layer list is for our IQ2_S file only.

**Four agents:**

```
llama-server -m Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf --mmproj mmproj.gguf -np 4 -c 230000 -ngl 99 -t 6 -tb 12 -fit off
  --load-mode none -fa auto -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 --poll 90 --lazy-mode on --backend-sampling
  --device CUDA0,CUDA1,CUDA2 -ts 1,0 --mmproj-device CUDA1 --moe-cache-mib 1400
  --override-tensor "blk\.(3|7|8|9|10|11|12|13|14|15|17|20|21|22|23|24|25|29|30|31|33|34|37|39)\.ffn_.*_exps\.=CPU"
```

Add `--spec-default` when the agents mostly edit existing files.

**One agent, 230K** — the same with `-np 1` and:

```
  --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 14
```

**One agent, 62K** — the fastest at generating, when the context is enough. No MoE cache; the experts of ten layers go to the GTX 1650:

```
llama-server -m Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf --mmproj mmproj.gguf -np 1 -c 62000 -ngl 99 -t 6 -tb 12 -fit off
  -fa auto -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --poll 90 --lazy-mode on --backend-sampling
  --device CUDA0,CUDA1 -ts 1,0 --mmproj-device CUDA1 --override-tensor "blk\.[0-9]\.ffn_.*_exps\.=CUDA1"
  --spec-default --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 256
```

### The current base of this repository

The series in [`patches/`](../patches) is now on llama.cpp master of 22 December 2026 (`feee865c`). The same profiles with that engine and
all 17 patches (CUDA 12.9, Windows), next to the engine of the previous tables. The last two values of each engine with four agents were
measured alternating both; a download was running on the PC during the runs of the new engine:

| Engine | 4 agents, total tok/s | 1 agent (230K, MTP 2), tok/s | other two agents during a 1920x1080 image |
|---|---|---|---|
| **`feee865c` + 17 patches** | 79.8, 82.5, 82.0 | 71.4 | 82.8 |
| `726e6340` + patches 0025–0029 | 82.9, 78.9, 82.3 | 71.5 | 82.2 |

The same speed: the spread between runs of one engine is larger than the difference between them. The published `run-agents.py`, whose
prompts are in English, gives 78.6 total for four agents and 73.1 (1080p) and 78.4 (4K) with `--images` on the new base.

The new base also builds on Linux for CPU and Vulkan, and the AMRF unit tests pass; its Vulkan speed was not measured.

### Not tested

* Prompts longer than ~6,000 tokens per agent: the speed with the 230K context nearly full is unknown.
* Hours of continuous use; images with the one-agent profile; AMD or Intel cards with the MoE cache.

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
