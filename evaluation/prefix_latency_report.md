The current implementation prioritizes complete answers. Numeric word counts and one-sentence rules were removed from the learning prompts. Necessary definitions, steps, formulas, assumptions and citations belong in the first answer; **More detail** adds optional depth. The previous short-answer measurements in `latency_followup.md` do not describe this configuration.

The processing optimization places unchanged evidence before the learning-level instructions. Ollama can reuse that evidence prefix when switching modes, instead of processing the same text again. The full excerpts and source IDs remain intact. The existing persistent explanation caches, single bounded generation queue, duplicate suppression and shared embedding resources remain in use. Search-evidence revisions are now independent of explanation revisions, so changing prompt wording does not force another Tavily request.

The controlled local check used Qwen3 1.7B, two CPU threads, 4096 context, streaming, thinking disabled and the same 350-token initial allowance for both layouts. All six requests returned the **exact same answer text and source IDs**. The first request warms each layout; the follow-up requests measured:

| Follow-up instruction | Prompt processing before → after | First token before → after | Total before → after |
| --- | ---: | ---: | ---: |
| Intermediate | 2.806 → 0.479 s | 2.857 → 0.504 s | 9.415 → 6.788 s |
| Expert | 2.684 → 0.459 s | 2.729 → 0.482 s | 9.035 → 8.129 s |

The answer content was unchanged. JSON whitespace varied, so the output-token counts varied too: 86 → 84 for Intermediate and 84 → 102 for Expert. The Expert request processed more output tokens yet still saved time through prompt reuse. Token decoding itself remains CPU-bound. These are individual controlled observations using an Answer schema to isolate input processing, not end-to-end measurements of every lesson's required content. A first request, changed evidence or an evicted prompt cache still needs normal input processing. Complex complete lessons can take longer.

Reproduce this check with `.venv/bin/python -m evaluation.prefix_latency_check --rounds 1`; `--rounds 2` also reverses layout order in the second round. This uses synthetic educational evidence and local Ollama only, with no Tavily requests or search credits. Exact timings, output-token counts, configuration and answer/evidence hashes are saved in [prefix_latency_latest.json](prefix_latency_latest.json).

Real-model boundary testing found that appending fresh schema-constrained JSON to an unfinished prefix was unreliable. Recovery now keeps the full schema and original evidence, increases the output allowance within actual available context, and regenerates a complete object under the original shared deadline. This is bounded by the existing retry setting. Successful complete output at a token boundary is accepted without another call; incomplete or invalid output is never cached as success. Retry metrics include the discarded attempt's work.

A live test deliberately started with a small 64-token allowance to force recovery. It returned the exact full supported answer with citation `c1` after one automatic recovery, taking 11.451 s across both attempts. This limit was used only to test recovery, not as a production answer-length target. See [boundary_recovery_latest.json](boundary_recovery_latest.json). The configured production mode allowances remain 350/650/1000 as initial resource safeguards, with automatic expansion when required and safe. Context, deadline and citation checks still apply.

Validation: 156 targeted tests passed, 5 opt-in live tests skipped, and the frontend production build passed. The real-model prefix and boundary checks above ran separately from that offline suite. No dependencies or retrieval providers were added.
