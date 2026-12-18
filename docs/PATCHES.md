# The patches

All patches apply on top of llama.cpp **b13190** (`e43fe3ba5c48839c749b328a44ea35cd85ce93df`), in the order of
[`patches/series`](../patches/series). Every new option is **off by default**: with none of them on the command
line the server behaves exactly like upstream llama.cpp b13190.

Every patch is self-contained and can be proposed upstream on its own (0020 and 0021 also apply alone on plain
llama.cpp). Patches 0022–0024 change behaviour by default, but only in a setup that upstream handled slowly (two GPUs
that alternate in every layer); each has an environment variable that restores the upstream path.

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

## Correctness

Generated text was compared token by token against unpatched llama.cpp (same seed, greedy) with prefetch off,
prefetch on, and prefetch + MTP + AMRF + reduced vocabulary: **identical** on the software Vulkan device used for
validation. Speculative decoding in llama.cpp never changes the text produced by the target model; AMRF and the
reduced vocabulary only change *how many* draft tokens are proposed.

## Porting notes (b13085 → b13190)

Upstream reworked `ggml_backend_sched` split inputs (`struct ggml_backend_sched_split_input`,
`ggml_backend_sched_split_input_requires_copy`, `ggml_backend_sched_copy_input`). Patches 0020 and 0021 were
rebased onto that API. The prefetch path (0021) has not yet been re-validated on real GPUs after this rebase,
which is why it is marked experimental.

## Regenerated series (December 2026)

All 12 patches were regenerated with `git format-patch` from the branch that builds our binaries (`custom-b13190`,
base `e43fe3ba`). The code of patches 0001–0021 is unchanged; only line offsets in the hunk headers moved, and with
the old files patch 0022 no longer applied. The full series was checked with `git apply` on a clean b13190 checkout.
