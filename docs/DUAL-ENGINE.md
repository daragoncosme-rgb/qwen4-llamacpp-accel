# The dual engine: one `llama-server.exe`, two engines

[`dual-engine/`](../dual-engine) is a small Windows program (.NET 8) that is named `llama-server.exe`, takes a normal `llama-server`
command line and starts one of two engines:

* **llama.cpp**: the original `llama-server.exe`, for example the one built with the patches of this repository; or
* **[Strata](https://github.com/Niko1221/Strata)** (MIT), an engine written for Qwen4-35B-A3B and a few other models.

With Strata, the options are translated and the HTTP answers keep the format of llama-server, so a program that launches and talks to
`llama-server` can use either engine. The only new option is the engine:

```
llama-server.exe --engine strata -m Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf --mmproj mmproj.gguf -c 230000 -np 4 --port 8080 ...
```

`--engine llama|strata`, or the environment variable `LLAMA_ENGINE`. Without either, llama.cpp is used. Each engine lives in its own
folder and is not modified: to update one, replace its folder or change its path in `motor-dual.json`.

> Neither engine is included here. Strata is the work of its authors; this program only starts it and translates.

## Measurements

RTX 3060 12 GB, i5-12400F, 32 GB DDR4-3200, Windows; the same IQ2_S file; 230,000 tokens of context in total; temperature 0; image
projector loaded. Strata 0.1.77 was measured through the dual engine, on 23 December 2026. llama.cpp (`llama-server` used directly,
base and patches of this repository) was measured on 22 December, and once more
on the 23rd through the dual engine (1 agent, new code: 63 tok/s). The tasks are the same. Single runs.

| | llama.cpp | Strata |
|---|---|---|
| 1 agent, new code: tok/s | 63–70 | **213** (196–216) |
| 1 agent, editing a large file: tok/s | 166 | **203** |
| 4 agents, new code: total tok/s, prompts included | 77–83 | **115** (34.6 per agent) |
| 4 agents, editing: total tok/s, prompts included | 94 | **117** |
| Prompts: tok/s | 530–1,100 | **1,250–2,260** |

**Almost full context.** One prompt of 188,202 tokens of source code was read in 99 s, **1,902 tok/s**, and the model found a value hidden in
the middle of it. The two follow-up questions reused the cached context and took 4 s each, generating at 107 and 117 tok/s.

* The single-agent answers contain a lot of text that repeats the prompt, which drafts guess well. A single run of the same task calling the
  Strata engine directly gave 136 tok/s, so expect a wide range.
* Loading takes 50–60 s from a SATA SSD. The first start with a model also prepares it (see below).
* A 1920x1080 image takes 0.5 s in the image encoder on the RTX 3060 and 7.8 s on a GTX 1650 (at 512 tokens).

## Setup

Windows x64, .NET 8 SDK, an NVIDIA card with at least 6 GB that Strata supports (the package we used needs Turing or newer: GTX 16xx, RTX
20xx and later).

1. Install Strata following its own instructions, and have a `llama-server.exe` (build this repository or download a release).
2. Build the dual engine, or unzip the ready build [`dual-engine/release/dual-engine-windows-x64.zip`](../dual-engine/release) (needs the
   .NET 8 ASP.NET Core runtime) and go to step 3:
   ```powershell
   dotnet publish dual-engine\src -c Release -o C:\dual-engine
   copy dual-engine\motor-dual.example.json C:\dual-engine\motor-dual.json
   ```
3. Edit `C:\dual-engine\motor-dual.json`: the three folders, and where to keep prepared models.
4. Point your program at `C:\dual-engine\llama-server.exe`.

**The first start with Strata prepares the model** with Strata's own tools (split, pack, MTP head, profile). It happens once per model,
needs about 15 GB and is best kept on an SSD: loading took 187 s from a hard disk against 47–80 s from an SSD. The original GGUF is still
needed, because the large lookup table (PLE) is read from its second file.

## How the options are translated

| llama-server | Strata |
|---|---|
| `-m` | the prepared model + the PLE table of the original file |
| `-c`, `-np` | context per slot = `-c` / `-np`, and parallel slots; `--kv-unified-per-slot N` sets the context per slot |
| `-ctk`, `-ctv` | `--kv`: `q8_0` → int8, `q4_0` → q4_0, `f16`/`bf16` → fp16, K `q8_0` + V `q4_*` → k8v4 |
| `-dev`, `-ts`, `-mg` | which card Strata runs on, as llama.cpp chooses its main one: the cards of `--device`, those with a share in `-ts`, `-mg`; without them the supported card with the most memory. Strata runs on one card (the log names the others) |
| `--spec-type none` | no drafts at all (`--suffix-draft 0 --lookup-max-t 0`, no MTP) |
| `--spec-type draft-mtp` | the MTP head, also with several slots (`--batch-mtp`) |
| `--spec-type ngram-*` | text-match drafts only, no MTP |
| `--spec-type draft-dflash*` + `-md PACK` | `"drafting": "dflash2"` + `--draft-model PACK`: Strata's server writes the DFlash2 options itself (one slot; PACK from Strata's `tools/dflash2_pack.py`) |
| other `--spec-type` values (`draft-simple`, `draft-eagle3`, ...) | no such drafter in Strata: the default, said in the log |
| `--spec-draft-n-max N` (`--draft-max`, `--draft-n`, `--draft`) | `--spec N` |
| `--spec-draft-p-min P` | `--spec-min-p P` |
| `--spec-ngram-mod-n-match`, `--spec-ngram-*-size-n` | `--suffix-draft N` |
| `--spec-ngram-mod-n-max`, `--spec-ngram-*-size-m` | `--lookup-max-t N` (at most 16) |
| `--spec-draft-sampling greedy/probabilistic` | `--no-coupled-draft` / `--coupled-draft` |
| `--spec-draft-vocab-file F` | `--mtp-draft-vocab F` |
| `-t N` | `--pool-workers N-1` (Strata's host thread also works the CPU expert pool) |
| `-C MASK`, `-Cr LO-HI` | `--pool-cores` (the logical processors of the mask, or the range) |
| `-ub N` (else `-b N`) | `--prefill N`: the prompt chunk, 256 to 32768 (llama.cpp computes the prompt in chunks of `-ub`) |
| `-lm mmap` / `-lm mlock`, `--mlock` | `--mmap-experts` / `--resident-experts` (the other modes: Strata's resident arena) |
| `--cache-ram N` | `--conversation-cache-mib N` |
| `--ctx-checkpoints N`; `--no-cache-prompt` | `--prompt-cache N`; `--prompt-cache 0` |
| `--checkpoint-min-step N` | `--prompt-cache-every N` |
| `--fit-target N[,...]` | `--vram-reserve-mib N` (the first value) |
| `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-*` | the same options |
| `--control-vector`, `--control-vector-scaled` (repeatable), `--control-vector-layer-range A B` | the same options |
| `--mmproj-device CUDAn` / `cpu`, `--no-mmproj-offload` | where the image reader runs: that card, the main card, or the CPU |
| `--chat-template-file F`, `--chat-template` with a Jinja text | this start uses that template (a copy of the tokenizer folder with it); a template *name* (chatml, ...) has no file: the model's own, said in the log |
| `--sleep-idle-seconds N` | `idle_unload_s` of Strata's server |
| `--reasoning-effort`, `--reasoning off` | `reasoning_effort` of Strata's server (off, low, high, xhigh; `medium` becomes high) |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `-s`, `-n`, `--reasoning-budget`, `--chat-template-kwargs`, `-j`, `-jf`, `-l` | defaults for the requests that do not set them; `top-k` above 64 becomes 64 |
| `--strata-<option> [value]` | `--<option> [value]`: any Strata engine option, as it is (llama.cpp never gets it) |
| `--strata-set key=value` | a key of Strata's server configuration (`value` is JSON, or text), e.g. `--strata-set idle_unload_s=600` |
| `--mmproj`, `--image-max-tokens` | Strata's image reader (see below) |
| `--host`, `--port`, `--api-key`, `-a`, `--jinja`, `--tools`, `--metrics`, `--slots` | the same behavior |
| `--lora`, `--embedding`, `--rerank`, `--pooling`, `--override-kv`, `--grammar` | Strata cannot do them, and a start without them would answer differently: **llama.cpp is started instead** |
| `-ngl`, `-sm`, `--override-tensor`, `--moe-cache-mib`, `-tb`, `-fa`, `--poll`, ... | no counterpart: Strata places and sizes everything itself |

The options that are translated, and those that have no counterpart, are listed in the log at each start
(`[motor] options passed to Strata: ...` and `[motor] no Strata counterpart: ...`). They also go into the `user_args` of Strata's server, so
its automatic adjustments do not change them.

* **Drafts.** Without `--spec-type`, one slot uses the MTP head (3 tokens, `--spec-min-p 0.5`) and several slots use only text-match drafts:
  with MTP, four agents were slower in our test (95 against 106 tok/s in total). `--spec-default` keeps this default.
* `StrataArgs` in `motor-dual.json` overrides any Strata option computed by the dual engine; the command line wins over it. `StrataEnv` adds environment variables.

**Nothing in the command line should stop the server from starting.** Options that the installed `llama-server` does not know (from its
own `--help`) are dropped with a log line. If the model is not one that Strata can run, or Strata fails to start, llama.cpp is started instead
(`"FallbackToLlama": false` turns this off).


## Other models Strata runs (Inkling-2-Mini, Muse Glimmer, Hy4-Flash, ...)

Strata runs more models than Qwen4-35B-A3B, each with its own engine (`strata-inkling`, `strata-glimmer`, ...). The dual engine does not
build their settings itself: it uses the **run config that Strata wrote for the model** (`strata launch --model-path FILE` writes it to
`%LOCALAPPDATA%\Strata\launch\<name>.json`).

* `--strata-config FILE` names that run config. Without it, the newest run config of Strata whose `--native` is the `-m` file is used.
* From the command line it takes `-np` (the slots), `-c` (the context, per slot as for Qwen4), `--strata-<option> [value]` and
  `--strata-set key=value`; the rest is what Strata chose for the model and this PC (its own fit of VRAM, RAM and drafter).
* The cards: the run config's choice (`"gpu"`), unless `--device` names more than one card. Then those with a share in `-ts`
  become Strata's layer split, Main last (the one of `-mg`, else the one with the most memory), with `"layer_split"` from the `-ts`
  shares (or from each card's memory without `-ts`). Strata may still keep a card without peer-to-peer access out of the expert
  pool: on an RTX 3060 + GTX 1650 (PCIe x4, no P2P) Inkling-2-Mini placed no experts on the GTX 1650 and ran at the same speed.
* Install the model's engine first (`strata launch` does it, or `strata update` for an installed one).

Measured: Inkling-2-Mini UD-Q8_K_XL (22.9 GB) on an RTX 3060 12 GB + RAM, 128K context, one slot: loaded in 105 s, 15.6 tok/s.

## What answers each request

| Request | Answered by |
|---|---|
| `/v1/chat/completions` (streaming, tools, images), `/v1/messages`, `/v1/responses`, `/v1/models` | Strata; chat answers carry llama.cpp's `timings` |
| `/completion` | Strata, converted to a chat request |
| `/health`, `/metrics`, `/slots`, `/props` | the dual engine, in the llama.cpp format |
| `/tokenize`, `/detokenize`, `/apply-template`, `/tools`, the web UI | an idle original `llama-server` without GPU |

The console also shows the lines of llama-server that front-ends usually read (timings, prompt progress, "server is listening"). The lines of
the dual engine itself start with `[motor]`: `[motor] activo=strata`, or `[motor] activo=llama motivo=<reason>`.

The child processes are in a Windows job object: when the dual engine ends, even if it is killed, they end too and free the GPU.

## Something we learned: do not map the PLE file twice

Strata reads the 20 GB lookup table with unbuffered random reads. If any other process has that file memory-mapped, Windows serializes these
reads: **7,130 rows/s instead of 26,400**, and prompts dropped from about 1,800 to 600 tok/s. Our own helper `llama-server` was doing
it. It now opens a dummy model of about 25 MB, with one empty layer and the real tokenizer and chat template, written once from the
original file.

## Limits

* Windows only. Strata mode works only with Qwen4-35B-A3B; anything else goes to llama.cpp.
* `/completion` is a chat request underneath: a raw prompt becomes a user message. Embeddings, reranking, infill and LoRA need llama.cpp.
* RAM: with one agent, the Strata process had 26 GB of private memory on our 32 GB PC.
* Not tested: hours of continuous use, two instances at the same time, `/v1/messages` and `/v1/responses`, other quantizations, other PCs.
