# Section-by-section audio verification

Audio no longer requires the entire text lesson to finish. The first completed,
validated section wakes audio preparation immediately. The existing bounded
worker prepares available speech before generating the next text section, so
browser playback can overlap subsequent Qwen generation. Neural processing
remains serial; no additional model, worker service or dependency was added.

An append-only audio stream retains the same artifact ID, sentence file URLs and
player instance while later sections arrive. An index scoped to document,
module, level, depth, source version, language, generation settings and voice
maps to the stream. Ordered section hashes and sentence metadata verify its
prefix. Replacing previously completed content invalidates the stream. Already
complete caches keep their existing content-based identity.

The full WAV and other completed downloads remain unavailable until the entire
source lesson and all its audio are complete. Partial audio survives restarts;
finished sentence files are reused. Source or speech failures retain playable
completed content and the original PDF lesson. Leaving Audio cancels future
section wake-ups; unfinished drafts are never read.

Validation:

- Full backend suite: 196 passed, 6 skipped in 9.52 seconds.
- The real-browser smoke test uses actual Piper audio with controlled Qwen
  fixtures. Its second text section was blocked until the browser had played
  the first section and reached a waiting state.
- On releasing that section, the existing player resumed at the new sentences
  without a Play click, artifact change, replay or position reset.
- Backend integration verifies the sequence: first text section, its speech,
  then second text generation; the first WAV is fetchable while the second
  text call is still blocked.
- Tests cover append-only content, restart reuse, changed-section invalidation,
  cancellation before the first section, citations and final WAV duration.

The raw browser result is in `media_browser_latest.json`. These are functional
ordering checks with simulated Qwen timing, not a new live-Qwen latency claim.
