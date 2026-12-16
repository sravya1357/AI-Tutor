# Actual Hindi failure investigation

Reproduced using the failed Audio manifest for the cabinet-secretary lesson (Easy), rather than the earlier two-sentence Union-Find fixture.

The persisted manifest reported `Narration did not use the selected audio language`, with zero completed clips and no saved scripts. The original three-segment request reproduced this failure in **19.541 seconds**: Qwen3 1.7B returned Hindi for segments 0/1, but copied segment 2 entirely in English. Piper was not reached. The language check was correctly rejecting English narration; lowering that check would conceal the problem.

Further local probes also exposed omitted source segments and Hindi statements that changed the source meaning. The former Hindi sensor example leaked unrelated wording into this administrative lesson. The earlier successful short Hindi fixture did not establish reliable Hindi generation for arbitrary PDF lessons.

Changes:

- Explicit Hindi system instructions, with the unrelated Hindi sensor example removed.
- Hindi/Telugu native narration uses one source segment per request, preserving progressive playback while avoiding later-segment omissions.
- At most one automatic regeneration of wrong-language segments from their original sources, sharing the original deadline. Valid segments are retained. This is direct narration generation, not translation/back-translation.
- Native-letter ratio counts letters, excluding combining marks from the numerator. English technical terminology remains allowed.
- Named subjects (such as `cabinet secretary`) participate in grounding checks so unrelated Hindi officials cannot silently replace the source subject.
- Failed state publication occurs after releasing the job marker, preventing an immediate Retry from seeing a stale active job.
- Audio script revision changed; canonical PDF text and slides are preserved. Invalid output is not saved or synthesized.

Final real-source probe: **26.239 seconds**, including one automatic correction. The first output was English; the correction was Hindi but omitted/replaced the cabinet-secretary subject and changed meaning. It was **rejected before caching or TTS**. This probe does not establish working Hindi narration for this lesson. No successful whole-lesson Hindi audio or pronunciation assessment is claimed.

The remaining blocker is the installed Qwen3 1.7B's multilingual generation quality on this material. The code now handles the failure more clearly and retries once automatically, but the lesson must continue to fail safely when the generated Hindi is ungrounded. Merely producing a valid Hindi WAV would not resolve factual correctness.
