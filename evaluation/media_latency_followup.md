# Audio and presentation wait diagnosis

Inspection of the active library found an English audio artifact for Fig. 3.27:
the underlying Easy lesson recorded 77.0095 seconds of generation, followed by
17.2113 seconds of audio preparation for 41 sentences. Its first playable audio
was ready 0.812 seconds after audio preparation began. The source lesson and
media timings are separate; previously the interface did not explain the wait
between these stages. Other saved source lessons recorded 58–444 seconds.

Both media formats intentionally depend on a complete validated text lesson;
these changes do not remove that prerequisite or shorten its content. Hindi and
Telugu can additionally require translation and consistency checks per sentence.
The earlier sub-second cache measurements do not describe this cold path.

Removed the unnecessary neural-queue dependency for slides, which only format
saved text. An isolated same-content test with a worker held for 0.5 seconds
measured 0.5041 seconds before and 0.0035 seconds after, producing the same nine
slides. This controlled measurement isolates queue overhead; it is not a claim
about live Qwen generation speed. Raw results: `media_queue_latency_latest.json`.

When lesson preparation immediately reuses a saved full explanation, media now
starts within the same request instead of waiting for another frontend poll.
The frontend checks audio readiness every 200 ms rather than every second, and
shows completed text sections, prepared sentences and translation/speech stages.
Playback can start before the full module WAV is downloadable.

Regression checks cover occupied-model slide preparation, immediate lesson-cache
reuse, audio recovery, citations, downloads and the existing tutor functionality.
