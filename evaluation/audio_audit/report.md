# Multilingual audio audit — 17 December 2026

**Recommendation: keep the existing RAG, queue and Piper engines. Do not switch TTS providers to solve the Hindi/Telugu script failures. Neither tested Qwen3 1.7B generation strategy is currently reliable enough for unattended teaching narration.**

Only evaluation scripts/results/WAVs were added. Application code, configuration, cached lessons, PDF files and installed models were not changed. Cached input SHA-256 checks matched after the audit. No models, packages or paid APIs were installed/used for inference.

## Method and limitations

Real Intel Core i3-1115G4, four logical CPUs, 7,584 MiB usable RAM, Python 3.12.3. Ollama 0.40.22 serves qwen3:1.7b, Q4_K_M; its digest starts `8f68893c685c`, matching the [official Ollama tag](https://ollama.com/library/qwen3:1.7b). The official tag also reports 2.03B GGUF parameters, so this metadata is not evidence of a wrongly installed model. Requests used `think: false`, temperature 0, two CPU threads, 4,096 configured context and up to 1,200 output tokens.

Twelve sequential cells: three existing cached topics × Hindi/Telugu × translation/direct narration; one trial per cell. Same source excerpt within each method pair. Basic: cabinet-secretary responsibilities (202 characters); mathematical: classroom Union algorithm and n−1/O(1)/O(n) claims (320); advanced: HRTF interpolation/linear weighting/sample rate (184). The mathematics is scoped to the cached PDF algorithm, not a universal complexity claim about every Union-Find implementation. The mathematical input is from a retained archived PDF; only read operations were performed.

Translation is an evaluation-only single-pass masked baseline, with protected terminology/numbers and the current final validator. It is **not an exact recreation of the former two-call translation/back-translation pipeline**. Direct uses the current production helper, including one optional wrong-language correction within its deadline. Different prompts, warm-cache effects and retries affect latency; this small sample is diagnostic, not a statistically representative benchmark.

Raw sources, prompts, outputs, timings and exact errors: [results.json](results.json). Speech samples and text attempts: [review.html](review.html). Review scoring sheet: [review_template.csv](review_template.csv). No native-speaker panel, listening-based pronunciation/naturalness score, ASR accuracy/WER or MOS measurement was performed. **Completed/passed below means automated checks only, never factual certification.**

## Actual generation results

| Topic | Language | Translation: result / seconds | Direct: result / seconds | Qwen calls: translation / direct |
|---|---|---|---|---|
| basic | hi | Check pass / 20.42 s | Rejected / 30.48 s | 1 / 2 |
| basic | te | Rejected / 97.27 s | Rejected / 120.12 s | 1 / 1 |
| mathematical | hi | Check pass / 21.38 s | Check pass / 44.96 s | 1 / 2 |
| mathematical | te | Rejected / 22.87 s | Rejected / 21.29 s | 1 / 1 |
| advanced | hi | Check pass / 13.46 s | Check pass / 35.05 s | 1 / 2 |
| advanced | te | Check pass / 32.27 s | Check pass / 19.60 s | 1 / 1 |

Translation passed automated checks in **4/6** cells; direct passed in **3/6**. All seven accepted outputs exhibited clear meaning, terminology, coverage or fluency problems on qualitative inspection. These counts must not be reported as translation/teaching accuracy percentages. Hindi translation was faster in all three pairs, but that does not make it safe or fluent. Direct spent two Qwen calls in every Hindi case because the initial output was English.

## Exact blockers

1. **Wrong-language copying:** direct Hindi first returned the English source unchanged. The original persisted cabinet-secretary failure likewise had two Hindi segments followed by one entirely English segment. This occurs before TTS.
2. **Meaning and terminology drift:** Hindi examples include `कल्पनागत अधिकारियों` (imaginary officials) instead of civil servants; `एंटीना ऑपरेशन` (antenna operations) in the mathematical lesson; and `हार्ड रेफ्रेंस टॉपलीक` as an invented HRTF expansion. Protected O(1)/O(n) alone do not preserve the statement.
3. **Telugu noncompletion/omission:** basic translation reached its generation limit at 97.27 s; basic direct timed out at 120.12 s. Mathematical translation dropped the protected placeholders; mathematical direct dropped numerical facts. Advanced Telugu passed the checks while omitting the HRTF content. Exact exception strings and returned outputs are in the JSON.
4. **Validator false acceptance and false rejection:** [validator_probes.json](validator_probes.json) shows a Hindi negation reversing “Each Union takes O(1)” being accepted, and the correct translation `कैबिनेट सचिव` being rejected because the English phrase was expected. Advanced Telugu repeats a six-word sentence three times, below the clause-length repetition guard. The acronym regex also misses plural `HRTFs`, so its omission is not protected. The native-letter threshold checks script presence, not meaning or fluent grammar.
5. **Existing cached content is not automatically ground truth:** a separate cached mathematical lesson claims 60 mm IPD / 5 m gives 12 degrees; consistent units give about 0.012 rad = 0.688 degrees under its stated small-angle formula. This cached error predates Audio and was not used as a benchmark input. See [upstream_cache_probe.json](upstream_cache_probe.json). Blindly translating canonical caches propagates such mistakes.

The observed failures are not missing Piper voice files. There was no model-not-found, unsupported-thinking-API or explicit out-of-memory error in these requests. That does not establish the absence of all memory pressure; kernel/runner peak RSS is not visible to this environment.

## Installed TTS: actual compatibility and latency

All three installed ~63 MB ONNX voices passed their native-language WAV probe and generated basic, mathematical and mixed-technical samples: **9/9 valid, non-silent, mono 22,050 Hz WAVs**. Probe time includes loading the voice; warm samples reuse that voice session.

| Language / installed voice | Load + native probe | Warm synthesis, three clips | Real-time factor range |
|---|---:|---:|---:|
| en / en_IN-navgurukul | 0.974 s | 0.239–0.473 s | 0.086–0.093 |
| hi / hi_IN-rohan-medium | 0.524 s | 0.346–0.464 s | 0.079–0.086 |
| te / te_IN-maya-medium | 0.534 s | 0.262–0.538 s | 0.081–0.085 |

Valid non-silent audio proves synthesis compatibility, **not pronunciation or naturalness**. The nine clips are provided for listening. Code inspection identifies pronunciation risks: `spoken_text()` expands O(...) into English “big O of ...” for every language, normalizes only a short acronym list, and leaves HRTFs and many technical words to Hindi/Telugu phonemizers. A language-aware pronunciation glossary should be reviewed independently of factual script content. No claim is made that an alternative voice sounds better without listening tests.

## RAM and latency interpretation

Main audit process sampled peak RSS: **316.6 MiB**, with one Piper session retained. Ollama reported **1,799.2 MiB** loaded-model allocation, CPU only, context 4,096. Whole-system used memory peaked at **6861.8 MiB** of 7,584.2 MiB, including unrelated processes. The external Ollama runner is outside the process namespace: **exact combined peak RSS is unavailable**. The API allocation is not peak resident RAM and must not be added to Python RSS as a measured total. Sampling interval was 100 ms; very short peaks can be missed.

TTS consumes fractions of a second here; script inference takes 13–120 s. More output allowance or a longer timeout would increase waiting and does not repair meaning. This pipeline is incremental by validated script/audio segment; it does not stream unvalidated Qwen tokens directly into speech.

## Additional diagnostics

A separate, deliberately incomplete 128-token Telugu prefix probe took 10.10 s and returned a partial native-script JSON string. Ollama reported 128 generated tokens / 9.259 s of evaluation (~13.8 tokens/s). This is a separate diagnostic, not the discarded full-budget completion, and was never passed to TTS. Full telemetry is in [followup.json](followup.json).

One historical-style back-translation check on the mathematical Hindi translation added **11.04 s** and another Qwen call. With the existing cached English MiniLM, similarity was **0.882**, but keyword coverage **0.600**, so the old combined 0.80/0.65 thresholds would reject it. The back-translation itself contained malformed “Excerpts” wording. This check can catch some errors, but high English embedding similarity cannot certify native-language meaning. Its separate process peaked at 258.8 MiB RSS including MiniLM/imports; that is not an incremental MiniLM-only RAM measurement. Offline mode prevented downloads.

## Free/open alternatives — researched, not installed or benchmarked

| Candidate | Coverage/relevance | Decision for this desktop |
|---|---|---|
| Existing Piper | English, Hindi and Telugu all synthesized locally. Voice licenses differ; local model cards are retained. | Keep as the default. There is no requested-language synthesis gap in these tests. |
| [AI4Bharat Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) | MIT code; released language-specific FastPitch + HiFi-GAN models include Hindi/Telugu. Its [inference guide](https://github.com/AI4Bharat/Indic-TTS/blob/master/inference/README.md) and [requirements](https://github.com/AI4Bharat/Indic-TTS/blob/master/inference/requirements-ml.txt) add Coqui TTS/PyTorch-related dependencies and old pins. | Candidate only if an actual voice/language gap or listening defect is demonstrated. Test one language in an isolated environment; verify checkpoint terms separately. No i3 latency/RAM/quality comparison is claimed. |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 weights; its [voice list](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) includes Hindi/English but not Telugu and cautions about limited non-English data. | Optional future Hindi voice comparison, not a Telugu solution. No local measurements. |
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | MIT; Hindi/Telugu; reference audio plus matching transcript; model file listed at 1.4 GB. | Defer: additional stack/weights/reference handling, unmeasured CPU latency/RAM. |
| [Indic-Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | Apache-2.0; Hindi/Telugu; card reports 0.9B F32 parameters. | Defer alongside resident Qwen on this memory-constrained machine; no measured coexistence or superiority. |
| [eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md) | Supports Hindi/Telugu without neural checkpoints. Standalone executable was not installed here. | Possible lightweight intelligibility fallback; robotic speech trade-off needs listening. Not locally benchmarked. |

Publisher cards now point to [Indic-Speak](https://huggingface.co/bodhan-ai/indic-speak), but its custom license and approximately 3.78B BF16 speech-LM listing make it unsuitable as an automatic “free, lightweight, open-source” replacement recommendation. It was not downloaded.

## Recommended implementation approach (not applied)

1. Keep the shared PDF/hybrid retrieval, selected difficulty, single bounded neural queue, one loaded Piper voice, incremental playback and persistent caches. Validate the canonical lesson against PDF evidence before treating it as an audio source.
2. For English, reuse approved cached teacher text with deterministic speech cleanup. Avoid another Qwen call solely to restate an already suitable lesson. Use Qwen restructuring only on demand when needed.
3. For Hindi/Telugu, prefer translating an approved teacher script over asking the same small model to invent a fresh lesson in another language. **Neither current Qwen route qualifies as reliable.** Before implementing, pilot a dedicated offline translator such as [IndicTrans2 En-Indic distilled 200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M), including source fidelity, bilingual review, CPU latency and peak RAM. This is a research candidate, not a tested winner; nothing was downloaded.
4. Use a bilingual glossary for names/technical terms, explicit condition/negation/formula coverage and repetition checks tolerant of short native-script clauses. The acceptance gate needs bilingual validation samples; English-only literal matching or English MiniLM round trips are insufficient. Do not lower checks just to obtain a Hindi/Telugu WAV.
5. Separate script caching from voice caching. Current script files sit inside an artifact keyed partly by voice identity, so changing a voice also invalidates scripts unnecessarily. Recommended script key: source/content version + document/module/level/language + translator/model/prompt/glossary. Recommended WAV key: script hash + voice/speaker + pronunciation-normalization revision + TTS settings. Reuse loaded embedding resources; do not re-index PDFs for Audio.
6. Generate only the selected language, retain the existing one-correction cap, and avoid per-sentence round-trip Qwen calls on the playback path. One direct rewrite of every English sentence, regenerating unchanged scripts after voice-only changes, and repeatedly retrying a known bad native result are avoidable costs.
7. Keep a memory admission check before any future model switch: system usage already approached the machine limit. Evaluate a translator/TTS candidate in isolation; unload an idle Qwen model if needed rather than keeping multiple large PyTorch models resident. Keep paid APIs out of the design.

Acceptance before rollout: bilingual source review across basic, equation-heavy and advanced topics; listening tests for names/acronyms/math and code switching; cold/warm first-audio and total times; restart/cache/deduplication tests; and measured combined process-tree RAM where the real runner is observable. Existing functionality remains unchanged pending that evidence.

Reproduce main audit: `.venv/bin/python evaluation/audio_pipeline_audit.py`. Optional follow-up: `.venv/bin/python evaluation/audio_audit_followup.py`. These scripts write only the evaluation directory and reuse installed/cached resources.
