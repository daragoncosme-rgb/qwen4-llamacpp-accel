# The patches

All 17 patches apply on top of llama.cpp **master of 22 December 2026** (`feee865ca632e12074ea7bf8b40f4ea4b4de5499`), in the order
of [`patches/series`](../patches/series). The command line options are **off by default**. The patches that change something
without an option (0001, 0022–0025, 0027–0029) say so below and, except 0001 and 0023, have an environment variable that
turns them off. (Up to 18 December the series was for b13190: see commit `131b7b7` of this repository.)

Patches 0022–0024 only matter in a setup that upstream handles slowly (two GPUs that alternate in every layer).

| # | Patch | What it does | Options |
|---|---|---|---|
| 1 | `0001` draft-mtp honours the per-call draft limit | The MTP drafter now stops at the remaining context / `n_predict` limit inside its loop (draft-simple already did). Before, it decoded positions that were thrown away afterwards. | always on, output unchanged |
| 2 | `0002` AMRF controller | **Adaptive MTP Rejection Feedback**: a tiny host-side controller learns, per sequence, how often each draft position is accepted (EMA with warm start) and picks the deepest position whose cumulative acceptance `P_d = a_1·…·a_d` stays above a threshold, with hysteresis, block decisions, warm-up and periodic probes so the depth can grow again. Includes a simulation test (`test-speculative-adaptive`). | `--spec-draft-adaptive`, `--spec-draft-adaptive-{window,threshold,hyst,n-min,block,probe,warmup}` |
| 3 | `0003` AMRF depth cap in draft-mtp / draft-simple | The drafters stop at the AMRF cap, so skipped positions cost neither draft decodes nor verification rows. | (uses 2) |
| 4 | `0004` server feedback | The server reports the exact number of proposed/accepted draft tokens of each verification to AMRF (replays from checkpoints are skipped so they do not bias the statistics). | (uses 2) |
| 5 | `0010` MTP profiling | Optional timers and counters of the MTP pipeline, printed at the end of each request. Adds synchronizations: for analysis only. | `--spec-draft-profile` |
| 6 | `0011` reduced draft vocabulary | With ~248k-token vocabularies the LM head dominates the cost of an MTP draft step. The MTP context can compute logits only for N tokens (plus control/EOG tokens) and scatter them to the full vocabulary. The target model still verifies with the full vocabulary, so **the output text does not change**; a token outside the subset only costs a rejected position. | `--spec-draft-vocab N`, `--spec-draft-vocab-file FILE` |
| 7 | `0012` dynamic vocabulary slots | N extra rows in the reduced LM head for context tokens that are outside the subset (prompt and generated text), recycled oldest first. Helps with long prompts (code, documents). | `--spec-draft-vocab-dyn N` |
| 8 | `0020` scheduler profiling | `GGML_SCHED_PROFILE=1` prints, per backend, splits, time spent copying split inputs and host weights (with bytes and GiB/s) and launching compute; `=2` also synchronizes after each split (exact compute time, no overlap). | env `GGML_SCHED_PROFILE` |
| 9 | `0021` prefetch of host weights (**experimental**) | With op offload (experts kept in RAM), the scheduler uploads the host weights of the *next* split while the current one computes (double-buffered, event-synchronized). Vulkan implements it with its transfer queue. Only for large ubatches (prompt processing) and not together with the MoE cache. Needs pinned memory (`--load-mode none`) to overlap. | `--prefetch-weights`, `--prefetch-weights-min-batch N` (default 512), env `LLAMA_PREFETCH_WEIGHTS=1` |
| 10 | `0022` scheduler events without pipeline parallelism | Without pipeline parallelism (for example with `--override-tensor` putting some layers' experts on a second GPU) the scheduler had no events and blocked the host with `ggml_backend_synchronize` on every backend change before copying the inputs of a split. Now the split inputs wait on the device (`ggml_backend_event_wait`), so the host can queue the whole graph while the GPUs alternate layer by layer. | on by default; env `GGML_SCHED_SYNC=1` restores the host sync |
| 11 | `0023` skip samplers that their parameters disable | An inactive DRY, XTC, typical-p, top-n-sigma or penalties sampler does nothing, but having no backend implementation it ended the part of the chain that runs on the GPU (`--backend-sampling`), so top-k / top-p / min-p / temperature stayed on the CPU. Inactive samplers are no longer added. | always on, output unchanged |
| 12 | `0024` CUDA: staged copies between GPUs without P2P | Without peer access (two different consumer cards on Windows) `cudaMemcpyPeerAsync` is staged by the driver and blocks the host until the source GPU finishes its queued work, so with a graph that alternates between the GPUs both cards end up waiting for the host. The copy now goes device→host on the source stream and host→device on the destination stream through a pinned ring buffer ordered by events; the host only waits if the ring wraps over a copy still in flight. | on by default (only without P2P); env `GGML_CUDA_NO_STAGED_COPY=1` restores the peer copy |
| 13 | `0025` images do not block the other slots | The server encoded each image inside its main loop, so one image stopped every request until it was done (22 s for 1920x1080 on a GTX 1650). The encode now runs on its own thread: only the slot that owns the image waits, the others keep generating. | on by default; env `LLAMA_MTMD_ENCODE_SYNC=1` restores the old behaviour |
| 14 | `0026` save slot states without pinning | Saving a prompt to the prompt cache registers its host memory with `cudaHostRegister`, which is done for *all* the GPUs and waits for the work queued on each of them. While an image was encoded on the second GPU, one save took 22,217 ms instead of ~15 ms and stopped the server again. **Needed together with 0025** when the projector runs on another NVIDIA card. | env `GGML_CUDA_NO_BATCH_PIN=1` (off by default) |
| 15 | `0027` top-k prefilter for CPU sampling | With CPU sampling each row built a list of the whole vocabulary (248,320 tokens). When the chain is penalties + top-k, only the largest top-k (+ penalized) logits are collected. Falls back to the full list for grammars, DRY, XTC, mirostat, etc. | on by default; env `LLAMA_SAMPLER_NO_PREFILTER=1` |
| 16 | `0028` only the sampling chains in use | With `--backend-sampling` the graph had one chain per *possible* output (up to 65 per slot); now one per row of the batch. | on by default; env `LLAMA_SAMPLING_ALL_CHAINS=1` |
| 17 | `0029` one top-k for all the rows | The backend samplers share a single batched top-k instead of one launch per row. | on by default; env `LLAMA_SAMPLING_NO_BATCH_TOP_K=1` |

**0027–0029 gave no clear end-to-end gain on our PC** (45.5 vs 44.7 tok/s with them on and off, one run each, together with
a scheduler change that is not in this series). They are cheaper in isolation (0027: 1.58 → 0.11 ms per sampled row on a Linux
CPU) and may help where sampling dominates; they can be dropped without affecting the others.

## Correctness

Generated text was compared token by token against unpatched llama.cpp (same seed, greedy) with prefetch off,
prefetch on, and prefetch + MTP + AMRF + reduced vocabulary: **identical** on the software Vulkan device used for
validation. Speculative decoding in llama.cpp never changes the text produced by the target model; AMRF and the
reduced vocabulary only change *how many* draft tokens are proposed.

That comparison was made for 0001–0021 on b13085/b13190. The new patches do not change the computation of the model; 0027
and 0029 can only pick differently between *exactly equal* logits at the top-k limit. No token-by-token comparison has been
made on real GPUs for the current base, and moving experts between GPU and CPU does change the rounding, as in upstream.

## Porting notes (b13085 → b13190)

Upstream reworked `ggml_backend_sched` split inputs (`struct ggml_backend_sched_split_input`,
`ggml_backend_sched_split_input_requires_copy`, `ggml_backend_sched_copy_input`). Patches 0020 and 0021 were
rebased onto that API. The prefetch path (0021) has not yet been re-validated on real GPUs after this rebase,
which is why it is marked experimental.

## Rebase onto llama.cpp of 22 December 2026

10 of the 12 older patches applied without manual changes. The conflicts of 0011 and 0021 were additions of both sides at the
same place. 0021 (prefetch) is still experimental: the CUDA backend does not implement it, it is disabled
when the MoE cache is active, and it has not been validated on real GPUs since it was first written for b13085. CUDA users
should look at the MoE cache instead ([TUNING.md, section 9](TUNING.md#9-the-moe-cache-with-a-mixed-quant-choose-the-layers-by-their-types)).
