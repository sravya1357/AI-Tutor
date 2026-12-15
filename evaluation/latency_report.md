Measured on December 15, 2026 using the local Intel i3-1115G4, 7.41 GiB usable system RAM and Qwen3 1.7B. These are individual observations, not a statistical benchmark or a guarantee.

The main avoidable work was automatic generation of other modes, repeated full prompt instructions, and web caches that disappeared on restart. Ollama token generation remains the dominant cost: the final PDF runs spent 11.36–19.66 seconds decoding, versus 2.75–4.16 seconds evaluating prompts. Model loading was approximately 0.001 seconds with keep-alive.

| PDF mode | Before: complete text available | After: first draft available | After: complete section |
| --- | ---: | ---: | ---: |
| Easy | 12.769 s | 3.516 s | 14.190 s |
| Intermediate | 27.550 s | 3.458 s | 21.516 s |
| Expert | 22.328 s | 4.787 s | 23.870 s |

The same fixed Union-Find excerpt was used in every run. Mode prompts, output ceilings and CPU settings changed intentionally. Before did not stream; actual model TTFT was not instrumented. After first-draft times measure the backend callback, excluding browser painting and transport. Easy and Expert completion times did **not** improve in this sample. Intermediate completion improved by approximately 22%. Streaming improves availability without making every complete generation faster.

With warm model/prompt caches and previously retrieved real Tavily evidence, supplementary Easy/Intermediate/Expert drafts appeared after 0.753/0.556/0.711 seconds and completed after 14.778/15.231/23.051 seconds. All three passed evidence validation with clickable-source provenance and exact supporting quotations. These figures exclude retrieval and queue waiting. Comparable before timings were not collected for this workload; no web-generation speedup is claimed.

One separate live Tavily retrieval used one credit: search 2.8043 s, content preparation 0.0027 s, ranking including MiniLM resource startup 1.8644 s, total 4.6731 s. Two relevant sources passed validation. Reopening the persisted evidence separately for each mode took approximately 0.0002 s with zero additional credits. No direct webpage extraction request is made by the backend.

Real loopback HTTP cache reads, 30 sequential requests per mode, returned PDF medians of 0.959/0.903/1.129 ms and supplement medians of 1.312/1.136/1.179 ms. First reads ranged from 0.892 to 11.939 ms. Web caches were reloaded from disk before each mode's first read. Cache fixtures contain the actual successful generated results, not mocked model responses; network and generation are excluded from cache-hit measurements.

After-run peak summed Python/Ollama/llama-server RSS ranged from 2347 to 2466 MiB. This excludes the development app and other desktop processes and may count shared pages more than once. The initial sampler omitted llama-server, so comparable before total memory is unavailable. API memory fields report the backend process's RSS separately.

The initial live web check caught a mismatch between expanded mode schemas and old short-field validation limits. Those rejected drafts were not cached. The validator now uses the same mode-specific limits as the schema; all three real-model checks subsequently passed. Failed, irrelevant, expired and incompatible results remain excluded from successful caches.

Detailed timings, token counts, hardware, methodology and limitations are recorded in [latency_latest.json](latency_latest.json). Targeted automated checks cover streaming order, continuation limits, unknown citations, malformed/interrupted output, cache persistence/expiry, configuration invalidation, duplicate requests, queue bounds, selected-mode pauses, shared PDF/web scheduling, timeout recovery and retained PDF history. No dependencies were added.
