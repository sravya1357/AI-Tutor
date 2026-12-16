Historical measurements: this report describes the earlier short-answer configuration. It has been superseded by completeness-first prompts without numeric word or sentence caps. See [prefix_latency_report.md](prefix_latency_report.md) for the processing optimization that preserves identical answer text.

The follow-up reduces the amount Qwen3 generates on the first click. All three PDF modes now start with a concise explanation; **More detail** requests the previous full treatment only when clicked. Both use the same PDF sources, stream progressively, retain citations and have separate persistent caches. Existing valid full explanations can satisfy a first concise request immediately. Web detail reuses the same Tavily evidence. A failed detail request leaves the concise result available.

Measured locally on the i3-1115G4 with Qwen3 1.7B and two CPU threads:

| PDF mode | Full explanation total | Concise explanation total | Full → concise output tokens | Full → concise decoding time |
| --- | ---: | ---: | ---: | ---: |
| Easy | 19.706 s | 7.066 s | 160 → 69 | 10.919 → 4.745 s |
| Intermediate | 25.040 s | 6.451 s | 302 → 91 | 22.281 → 6.215 s |
| Expert | 21.359 s | 7.634 s | 257 → 108 | 18.446 → 7.506 s |

These are individual samples using the same fixed Union-Find passage, streaming, model and token ceilings. Outputs intentionally differ in length; full detail remains available. Later verification had warm prompt caches. The first full Easy run also had an unexplained additional pre-token wait, so raw totals must not be treated as a controlled speed ratio. Decoding durations and output-token counts show the reduction in model work independently of that wait. Time per token remained around 67–74 ms; this change does not claim faster token decoding.

The final Easy web supplement completed in 7.954 s, with its first draft at 0.699 s, against 24.565 s total for the unchanged full prompt on the same short PDF context and saved Tavily evidence. Full versus concise model generation took 19.914 versus 7.594 s; output tokens dropped from 240 to 107. The full run included additional embedding startup, and the final concise run had warm prompt caches. Retrieval time is excluded and no additional Tavily credits were consumed. Intermediate/Expert web variants passed earlier evidence checks; they were not rebenchmarked after the last per-field prompt adjustment, so no final numeric speedup is claimed for those variants.

A separate comparison kept the answer text identical and tested one, two and four CPU threads twice each. Median TPOT was 90.564, 65.699 and 70.758 ms respectively. JSON whitespace caused small output-token differences, so normalized TPOT is the appropriate comparison. Two threads remain the default; no thread-setting speedup over the previous default is claimed.

Quality checks caught short mathematical statements that lost amortized-bound conditions. For concise PDF output, the backend now restores the exact bound sentence only when the cited PDF explicitly supplies both rank/size and path-compression conditions. This needs no second model call. A short web draft can reuse the existing evidence-verified clarification when its source supplies that same bound; it must still pass the unchanged relevance threshold. Unsupported evidence continues to fail rather than entering the success cache. Earlier rejected web drafts are retained only as failure observations, not successful timings.

No dependencies or additional retrieval providers were introduced. The final targeted suite covers separate detail caches, cached-full reuse, streaming with query parameters, duplicate suppression, timeout recovery, retention of concise content after detail failure, citation validation and exact PDF-bound preservation. Detailed observations and limitations are in [latency_followup.json](latency_followup.json); the previous measurements remain in [latency_report.md](latency_report.md).
