# Direct multilingual audio: implementation and measured results

The audio pipeline now generates teaching narration directly in the selected language with existing Qwen3 and cached PDF-grounded mode content. It no longer translates an English draft or back-translates output. All requests retain `think: false`, zero temperature, configured CPU threads and Ollama keep-alive. Native-language examples are included in the same request, with no extra model call. No dependencies or providers were added.

Small batches (at most three source sentences, bounded by `AUDIO_SCRIPT_BATCH_CHARACTERS`) preserve progressive playback. One validated script batch serves several TTS segments. A segment may contain multiple spoken sentences; highlighting covers that segment. Full cached lesson content is processed through subsequent batches rather than truncated to a whole-lesson token cap. Generation errors are reported, never treated as complete narration.

Scripts and audio are cached by document, module, difficulty, language, actual source content/version, script revision/settings, Qwen configuration and voice identity. Append-only section hashes retain existing clips as later lesson sections arrive. Saved scripts survive TTS failure and reopening. Script settings invalidate Audio independently of Text/Slides. The single existing queue/inference lock remains in use. The transcript is collapsed initially and shows the actual selected-language narration when opened.

Piper's configured model and locale are checked, followed by a nonempty WAV synthesis probe once per voice identity per process before script generation. English, Telugu and Hindi probes all passed using installed Navgurukul, Maya and Rohan voices respectively; no downloads occurred. Only one voice session is retained.

Validation checks exact source/segment IDs and order, writing system (allowing English technical words), unchanged numbers, literal notation/technical anchors or known technical transliterations, and repetition. A real initial Telugu run exposed repeated unsupported sentences; the final validator rejects that output. These checks **do not prove full factual equivalence or fluent multilingual narration**. Failed scripts are neither saved as successful scripts nor sent to TTS. Canonical Text lessons remain available.

## Actual local measurement

Reproduce with `.venv/bin/python evaluation/multilingual_audio_check.py`. Data: [multilingual_audio_latest.json](multilingual_audio_latest.json).

Real `qwen3:1.7b`, CPU, 4096 context, installed Piper voices, one fresh run per language using an isolated two-sentence Union-Find lesson. English used Easy, Telugu Intermediate and Hindi Expert. This is not a whole-PDF/module benchmark. Voice probe time is measured separately and excluded from first-playable/total values below.

| Language | Voice probe | First playable | Total preparation | Qwen calls | Saved-cache p95 (20 reads) |
|---|---:|---:|---:|---:|---:|
| English | 0.942 s | 5.716 s | 6.002 s | 1 | 0.685 ms |
| Telugu | 0.481 s | No playable narration | Rejected at 30.712 s | 1 | Not applicable |
| Hindi | 0.480 s | 11.986 s | 12.351 s | 1 | 0.748 ms |

English script generation was 5.440 s; its two TTS clips took 0.265/0.284 s. Hindi script generation was 11.497 s; TTS clips took 0.465/0.384 s. Both saved-cache tests made zero additional Qwen calls. No original translation-pipeline baseline was remeasured, so these values do not establish a before/after speedup. Fresh English now includes a Qwen call that direct English readout previously avoided.

Python peak sampled RSS: **267.2 MiB** for this isolated media process. Ollama's API reported **1,799.2 MiB** loaded-model allocation, zero GPU allocation, context 4096. The visible Ollama process RSS excludes its runner and must not be used as total model RAM. Whole-system used memory peaked at 6,411.4 MiB, including unrelated processes. These figures do not establish peak full-application memory on every 8 GB machine.

## Limitations and validation

- Telugu TTS is installed and synthesizes its native probe, but actual Telugu narration from this Qwen3 1.7B did not preserve source terminology/meaning reliably. The final run was rejected before caching or synthesis. Direct Telugu generation is implemented, but cannot be called reliable on this model based on these tests.
- Hindi passed automated source/terminology checks and produced playable audio; its phrasing remains awkward. No bilingual human semantic review or listening pronunciation assessment was performed. English technical terminology in native voices still needs pronunciation review.
- Cached English narration and source grounding are preserved; teacher-like style depends on model quality. No unsupported claim of multilingual factual accuracy is made.
- Automated tests cover all nine language/difficulty combinations with fixtures, script validation, thinking disabled, queue deduplication, append-only playback, TTS failure/retry, persistent cache recovery, missing/mismatched voices and independent invalidation. Real-model measurements cover the three rows above only.
