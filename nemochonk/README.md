# NemoChonk-Nano-95B on an RTX 3060: faster Strata engine

Seven patches for the NemoChonk engine of **[Strata](https://github.com/Niko1221/Strata)** (MIT), with every measurement and its log.
With them, the 26.8 GB `UD-IQ2_XXS` GGUF of NemoChonk-Nano-95B-A7B-Preview (95B parameters) runs on a 12 GB card at **50 tok/s**, or **54 tok/s** with the MTP
drafter on an old GTX 1650, with room for **245,760 tokens of context**.

PC: RTX 3060 12 GB, i5-12400F (6 cores, AVX2), 32 GB DDR4-3200, Windows, CUDA 12.9, 25 December 2026. Base: Strata commit `464a7bde8`.

> **Status.** Measured with the engine's own commands (`gen`, `spec`, `longctx`, `golden`). Chatting through Strata's server (`--serve`) and its
> panel is **not tested yet**, and the panel still rejects this GGUF. Model weights and the engine binary are not included here.

## Results

Generation speed, 4 short prompts, 128 tokens each, 245,760 tokens of context reserved, KV q8_0, 6 CPU threads. Median of 5 alternating passes
[minimum–maximum], tok/s.

**First round**

| Prompt | Patch 1 (the model loads) | + patch 2 (IQ1_S on SIMD) | |
|---|---|---|---|
| `csharp` | 35.7 [35.5–36.2] | 47.7 [47.1–48.5] | +34% |
| `explica` | 37.2 [35.1–38.1] | 47.9 [46.5–48.4] | +29% |
| `razona` | 34.3 [32.3–34.7] | 47.1 [46.3–48.5] | +37% |
| `refactor` | 32.4 [30.8–32.5] | 46.2 [46.0–46.9] | +43% |
| **Mean** | **34.9** | **47.2** | **+35%** |

**Second round**

| Prompt | Start of the round | + aligned loads | + MTP on the GTX 1650 |
|---|---|---|---|
| `csharp` | 48.1 [47.1–48.3] | 50.2 [50.1–50.3] | 51.1 [50.9–51.4] |
| `explica` | 48.4 [48.3–48.8] | 50.6 [50.2–51.1] | 51.0 [49.7–52.0] |
| `razona` | 48.0 [47.4–48.2] | 49.5 [48.2–49.8] | 58.5 [56.0–59.6] |
| `refactor` | 46.8 [46.6–46.9] | 48.5 [47.7–48.6] | 55.1 [52.6–56.1] |
| **Mean** | **47.8** | **49.7 (+4.0%)** | **53.9 (+12.8%)** |

The prompts are in Spanish: write an LRU cache in C#, explain virtual memory, a train problem, and refactor a method. They have 45 to 71 tokens, so their
prefill speed (60–130 tok/s) says little; the next table is the one to look at for long prompts.

**Filling the context** (`longctx`, no MTP, one pass):

| Tokens in context | Generation | Prefill of that stretch |
|---|---|---|
| 2,176 | 45.5 tok/s | 706 tok/s |
| 32,896 | 45.9 | 717 |
| 65,664 | 47.8 | 712 |
| 131,200 | 47.8 | 682 |
| 245,128 | 45.1 | 614 |

When full, the KV cache takes 1.47 GiB and the card gives up 299 of its 3,554 resident experts. The filler text repeats a block of about 9,200 tokens; a varied
document may hit fewer cached experts and be somewhat slower.

## The patches

| | What it does | Effect |
|---|---|---|
| 0001 | Reads Q5_K and Q6_K trunk tensors | Before: `unsupported gguf dtype 13 for output.weight` |
| 0002 | IQ1_S experts use the AVX2 / AVX-512 kernel that was already there; the dispatch started at code 32 and IQ1_S is 31 | **+35%** |
| 0003 | Reads the MTP head from a GGUF (Q8_0 with MXFP4 experts) | needed by 0005 |
| 0004 | Pins the expert RAM in 512 MiB pieces on Windows, where one large block is refused | see 0007 |
| 0005 | `--dmtp5-device N`: the MTP drafter runs on a second card | **+8.5%** over 0006 |
| 0006 | Aligned loads in the Q4_K / Q5_K kernels | **+4.0%** |
| 0007 | Makes 0004 opt-in (`NCX_PIN_CHUNKED=1`), and `spec` reports the generation speed without the prefill | – |

0002 changes four lines, and helps any PC that computes IQ1_S experts on the CPU.

## Build and run

Windows, Visual Studio 2022 (C++), CMake 3.24+, Ninja, a CUDA toolkit. From an "x64 Native Tools" prompt:

```
powershell -ExecutionPolicy Bypass -File nemochonk\scripts\prepare.ps1 -Dest C:\src\Strata-nemochonk
nemochonk\scripts\build.bat C:\src\Strata-nemochonk C:\src\build-nemochonk "75;86"
```

Without MTP, one card:

```
ncx gen --model NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --prompts nemochonk\scripts\prompts.json --max-prompts 4 --gen 128 ^
  --ctx 245760 --kv q8_0 --cpu-experts 6
```

With the MTP drafter on the second card:

```
set CUDA_VISIBLE_DEVICES=0,1
set NCX_MTP_DEPTH=1
set NCX_DCUT=0
ncx spec --model NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --prompts nemochonk\scripts\prompts.json --max-prompts 4 --gen 128 ^
  --ctx 245760 --kv q8_0 --cpu-experts 6 --dmtp5 mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --dmtp5-device 1
```

* **Set `--cpu-experts` yourself** (your number of physical cores). Without it the engine measures the PCIe link at each start and decides with a cut at 18 GB/s; ours
  measured 17.4 one time and 24.4 another, so the speed changed from one start to the next.
* The second card needs `sm_75` (GTX 16xx) or newer; the drafter uses 3.15 of the 4 GiB of the GTX 1650.
* `NCX_PIN_CHUNKED=1` is worth trying if you read long prompts and write little, with one card only.

## What did not help

One pass each unless noted; differences under 2% are noise.

| Idea | Result |
|---|---|
| No CPU experts at all (`--cpu-experts 0`) | 41.0 against 46.6 tok/s with 6 threads |
| 5 or 12 CPU threads instead of 6 | −3% / −2% |
| GTX 1650 as a store for experts (`--peer-device 1 --peer-pool`) | **−34%** |
| RAM pinned in pieces (`NCX_PIN_CHUNKED=1`) | long prefill +18 to +24%, generation −9 to −12% |
| CPU threads that spin instead of sleeping (`NCX_CPU_SPIN_US=2000`) | −1 to −2% |
| `--vram-reserve-mib 64`, `--tmax 512` | +1.5%, noise |
| KV bf16 / q8_0 / q4_0 with a short chat | 47.9 / 47.8 / 47.5: no effect. Full, they take 2.34 / 1.46 / 1.00 GiB |
| A GDP kernel for K formats only (5 passes) | 49.5 against 49.7: removed from the series |
| MTP on the RTX 3060 itself | it evicts 1,170 experts. Depth 1 / 2 / 3: +16% / +5% / +12% against the slower plain run of the same process, prefill included |

## Quality

2,240 positions with forced tokens. KL is over the reference's 64 most likely tokens.

| Comparison | Mean KL | Same top-1 | NLL |
|---|---|---|---|
| Before 0002, against no CPU experts | 0.00878 | 97.46% | 1.2840 → 1.2858 |
| **With 0002**, against no CPU experts | 0.00628 | 97.54% | 1.2818 → 1.2868 |
| 0006, against the build before it | 0.00000 | 100% | 1.2865 → 1.2865 |

0002 rounds differently (int8 activations), so greedy text is not identical; the difference is no larger than the one that already existed between
using the CPU or not. The engine's unit tests pass.

With MTP, the large model still decides every token, but it checks two rows at a time and can round differently: over 256 tokens, the text matched the run without MTP for 44% of the
length on average before the first difference. The quality of that text was not measured separately.

## Files

* [`patches/`](patches): apply in order on `464a7bde8`.
* [`scripts/`](scripts): `prepare.ps1`, `build.bat`, `bench.py` (alternating A/B runs), `quality.py`, and the tokenized prompts.
* [`results/runs.csv`](results/runs.csv): every generation run. [`results/logs/`](results/logs): the engine's output for each. `final1_*` and `final2_*` are the tables above.
  File paths were shortened. `final2_*` was built just before the K-format GDP kernel was removed: `final2_aligned-loads` ran without it.

`prepare.ps1`, `build.bat` and `bench.py` are cleaned-up versions of the scripts we used and have not been run on a second PC.

## Not tested

`--serve`, several turns, saved conversations with MTP on the other card, MTP with a long history, temperature above 0, images, Linux, AVX-512, other cards and other quantizations.

## Credits

The engine is Strata, by Niko1221 and contributors (MIT). Patches and documentation: Claude (Anthropic), directed and tested by David Aragón Cosme. MIT.
