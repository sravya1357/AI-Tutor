# Audio latency implementation — 17 December 2026

Implemented independent script/WAV caches, then tested and enabled the approved local translator after model access was accepted.

- Validated scripts now have document/module/difficulty/language/content/configuration keys that exclude voice identity. Existing artifact-local scripts remain readable and are migrated when preparation resumes. Existing ready audio IDs and cached lessons are not invalidated.
- A separate WAV cache uses actual normalized spoken text, language and voice/speaker identity. Missing clips reuse validated WAVs; corrupt cache entries are resynthesized. Hard links avoid duplicating PCM storage when supported; copying is the fallback.
- The existing bounded queue, inference lock, progressive player, canonical PDF content, modes, slides, History restoration and permanent deletion remain in place.
- The optional pinned IndicTrans2 200M CPU backend is installed and enabled locally for Hindi/Telugu. English keeps its existing path. CPU dependencies are listed separately in `requirements-audio-translation.txt`. No additional Qwen call is made for native audio.

## Real measurements

Measured with a short existing cached English Union/Find lesson, real Qwen3 and two actual installed Piper voices, in temporary artifacts. This is not a Hindi/Telugu translator or full-module benchmark.

| Operation | Measured time | Qwen calls |
|---|---:|---:|
| Initial script/audio preparation | 12.9076 s | 1 |
| Prepare the same lesson in another installed voice | 1.4447 s | 0 |
| Prepared backend cache read, p95 of 20 reads | 0.730 ms | 0 |
| Repair one missing artifact WAV using the shared WAV cache | 0.0116 s | 0 |

The voice-change run performed fresh voice verification/synthesis but reused the scripts. Missing-clip repair made zero Piper synthesis calls as well. Initial preparation and a voice change are different operations; these numbers must not be advertised as a whole-module before/after speedup or browser playback latency. See [audio_cache_latency_latest.json](audio_cache_latency_latest.json).

## Approved model: access resolved and integration completed

The earlier 401/403 access block was resolved after repository approval. The pinned
model and reviewed local code were downloaded and checksum-verified. CPU Torch
2.6.0, Transformers 4.51.3, IndicTransToolkit 1.1.1 and SentencePiece 0.2.0 were
first tested in an isolated venv, then installed in the application venv. `pip check`
and a real existing MiniLM embedding call passed (384 finite dimensions).

Greedy decoding was selected after comparing beam 1 and beam 5 on cached basic,
mathematical and advanced inputs. Protected terms/formulas/numbers, native-script
validation and no-truncation splitting preserve the input lesson. The existing
bounded queue/inference lock serializes translation and synthesis. Separate caches
reuse scripts across voices and audio across preparations; native configuration
changes invalidate native derivatives without invalidating English or slides.

### Actual timings and resource use

| Real browser operation | First playback | All seven sentences ready |
|---|---:|---:|
| Hindi, including cold translator load | 10.058 s | 20.976 s |
| Telugu, translator already loaded | 4.221 s | 14.140 s |
| Hindi cached replay | 0.162 s | 0.205 s |

These are selection-to-playback timings from an isolated browser PDF with an
existing cached English lesson fixture. English text generation is deterministic
in that test; native translation and Piper synthesis are real, with **zero native
Qwen calls**. They do not include generating a new PDF's Text lesson and do not
predict arbitrary module preparation time. Raw browser results:
[translation_browser_latest.json](translation_browser_latest.json).

The separate integration process translated three topics in both languages with
three repeats each (18 validated outputs), synthesized all six topic/language
samples, and prepared the complete seven-sentence module in both languages.
Peak process RSS was **2141.3 MiB**, with minimum system available RAM **2182.4 MiB**.
This measures the translator/Piper process, not all browser/Ollama processes
combined. See [indictrans_integration_latest.json](indictrans_integration_latest.json)
and the beam comparison in [indictrans_pilot_latest.json](indictrans_pilot_latest.json).

Additional Union-Find tests preserved negation, `O(alpha(n))`, `O(log(n))`, `n-1`
and the distinction between a single-operation bound and amortized cost; actual
outputs are in [translation_edges_latest.json](translation_edges_latest.json).
Hindi uses some literal wording (e.g. “निर्धारित सदस्यता” for set membership and
“कीमत” for computational cost). This is useful output, not native-teacher fluency
certification. No qualified listening panel, MOS or pronunciation accuracy score
was collected. Existing source-lesson errors are not corrected by translation.

Previous Qwen runs were slower and unreliable (roughly 13–45 seconds for Hindi
excerpts and Telugu runs reaching 97–120 seconds/failure). Different excerpts and
full-module tests are not a matched before/after benchmark; no whole-module speedup
percentage is claimed. Historical outputs remain in `audio_audit/`.

The local `.env` now selects `AUDIO_TRANSLATION_BACKEND=indictrans`; other installs
default to `qwen` until optional assets/dependencies are installed. Setup manifests
record download-time verification flags, not current runtime configuration. Tests
and configuration are the source of truth for the enabled local backend.

## Verification

Full regression suite: 255 passed, 6 skipped. Targeted audio/setup suite: 77 passed. Production frontend build passed. Tests include voice-only script reuse without model calls, source/configuration/language isolation, invalid script and WAV rejection, missing/corrupt file recovery, source changes, restart, deduplication and gated-download safety. Browser regression passed: progressive playback, controls, silent slides, exports, mobile layout and History restoration/permanent removal.
