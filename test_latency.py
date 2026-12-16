"""Offline regression checks for progressive lessons, durable caches and the queue."""
from contextlib import contextmanager
import json
from threading import Event

import httpx
import pytest

import generation as gen
import learning
from lesson_queue import LessonExecutor
from web_learning import TTLCache


def test_concise_bound_keeps_exact_cited_pdf_conditions_without_another_model_call(monkeypatch):
    bound = "With union by rank and path compression, a sequence of m operations takes O(m alpha(n)) amortized time."
    calls = []
    def generate(*args, **kwargs):
        calls.append(1)
        return gen.ExpertLessonPart(explanation="Find takes O(m alpha(n)) time.",
                                   technical_analysis="Without balancing, Find can take O(n).",
                                   chunk_ids=["c1"], supplements=[])
    monkeypatch.setattr(gen, "generate", generate)
    chunk = dict(id="c1", page=1, heading="Find", text=bound+" Find follows parent pointers to the root. Without balancing, Find can take O(n).")
    result = learning.render_part(dict(topic_index=0, heading="Find", chunks=[chunk], expanded=False), "expert")
    assert result["explanation"] == bound and calls == [1]
    assert result["sources"] == [chunk]
    # No inferred correction when the cited passage does not state both conditions.
    assert learning.preserve_bound_conditions("Find costs O(alpha(n)).", [dict(text="Path compression can improve Find.")]) == "Find costs O(alpha(n))."


def mock_stream(monkeypatch, batches):
    calls = []
    @contextmanager
    def stream(method, url, **kwargs):
        calls.append(kwargs["json"])
        events = batches[len(calls)-1]
        yield type("Stream", (), {"status_code": 200, "is_success": True,
                                  "iter_lines": lambda _: iter(json.dumps(e) for e in events)})()
    monkeypatch.setattr(httpx, "stream", stream)
    return calls


def test_progress_precedes_completion_and_metrics_exclude_thinking(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:1.7b")
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
    updates = []
    calls = mock_stream(monkeypatch, [[
        {"message": {"thinking": "private analysis", "content": '{"answer":"Find follows parent pointers'}},
        {"message": {"content": ' to the root.","chunk_ids":["c1"]}'}, "done": True,
         "eval_count": 32, "prompt_eval_count": 100, "eval_duration": 1200000000},
    ]])
    result = gen.generate(gen.Answer, "Explain Find", [dict(id="c1", text="Find follows parents to the root.")], on_progress=updates.append)
    assert result.chunk_ids == ["c1"]
    assert updates[0]["draft"]["answer"] == "Find follows parent pointers"
    assert "private analysis" not in json.dumps(updates)
    assert updates[-1]["timings"]["output_tokens"] == 32
    assert updates[-1]["timings"]["first_token_seconds"] is not None
    assert calls[0]["think"] is False and calls[0]["stream"] is True
    assert calls[0]["keep_alive"] == "30m"


def test_mode_changes_keep_the_full_evidence_prefix_and_output_allowance(monkeypatch):
    chunk = dict(id="c1", text="Find follows parent pointers to the root. Path compression changes the visited pointers.")
    event = dict(message=dict(content=json.dumps(dict(answer=chunk["text"], chunk_ids=["c1"]))), done=True)
    calls = mock_stream(monkeypatch, [[event], [event]])
    for mode in ("easy", "expert"):
        result = gen.generate(gen.Answer, f"Explain {mode} Find completely.", [chunk], max_output=350,
                              on_progress=lambda _: None)
        assert result.answer == chunk["text"]
    prefixes = []
    for payload in calls:
        prefix, task = payload["messages"][1]["content"].split("\nTask: ", 1)
        assert json.loads(prefix.removeprefix("Excerpts: ")) == {"c1": chunk["text"]}
        assert payload["options"]["num_predict"] == 350
        assert "completely" in task
        prefixes.append(prefix)
    assert prefixes[0] == prefixes[1]


def test_length_limit_expands_allowance_and_preserves_the_full_answer_schema(monkeypatch):
    monkeypatch.setenv("OLLAMA_MAX_CONTINUATIONS", "1")
    calls = mock_stream(monkeypatch, [
        [{"message": {"content": '{"answer":"Find follows'}, "done": True, "done_reason": "length", "eval_count": 10}],
        [{"message": {"content": '{"answer":"Find follows parents.","chunk_ids":["c1"]}'}, "done": True, "done_reason": "stop", "eval_count": 8}],
    ])
    updates = []
    result = gen.generate(gen.Answer, "Explain", [dict(id="c1", text="Find follows parents.")], on_progress=updates.append)
    assert result.answer == "Find follows parents."
    assert len(calls) == 2 and calls[1]["messages"] == calls[0]["messages"]
    assert calls[1]["options"]["num_predict"] > calls[0]["options"]["num_predict"]
    assert calls[1]["format"] == calls[0]["format"]
    assert updates[-1]["timings"]["continuations"] == 1
    assert updates[-1]["timings"]["output_tokens"] == 18


def test_budget_expansion_respects_actual_context_capacity(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    calls = mock_stream(monkeypatch, [[dict(message=dict(content='{"answer":"unfinished'), done=True,
                                          done_reason="length", prompt_eval_count=3960)]])
    with pytest.raises(gen.GenerationError) as error:
        gen.generate(gen.Answer, "Explain", [dict(id="c1", text="PDF evidence")], max_output=350, on_progress=lambda _: None)
    assert error.value.code == "output_limit"
    assert len(calls) == 1


def test_known_length_failure_starts_with_more_room_without_dropping_evidence(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    event = dict(message=dict(content='{"answer":"Complete explanation.","chunk_ids":["c1"]}'), done=True)
    calls = mock_stream(monkeypatch, [[event]])
    result = gen.generate(gen.Answer, "Explain completely", [dict(id="c1", text="Complete PDF evidence.")],
                          max_output=350, resume_from_limit=True, on_progress=lambda _: None)
    assert result.chunk_ids == ["c1"]
    assert calls[0]["options"]["num_predict"] > 700
    assert calls[0]["options"]["num_ctx"] == 4096
    assert "Complete PDF evidence." in calls[0]["messages"][1]["content"]


def test_section_recovery_avoids_repeating_the_whole_oversized_answer(monkeypatch):
    calls = mock_stream(monkeypatch, [[dict(message=dict(content='{"answer":"unfinished'), done=True,
                                          done_reason="length", prompt_eval_count=300, eval_count=350)]])
    with pytest.raises(gen.GenerationError) as error:
        gen.generate(gen.Answer, "Explain", [dict(id="c1", text="PDF evidence")],
                     split_on_limit=True, on_progress=lambda _: None)
    assert error.value.code == "output_limit" and len(calls) == 1


def test_recovery_splitting_retains_all_source_text_and_is_bounded():
    chunks = [dict(id="c1", text="First source."), dict(id="c2", text="Second source.")]
    pieces = learning.split_for_recovery(dict(topic_index=0, heading="Topic", chunks=chunks))
    assert [c for p in pieces for c in p["chunks"]] == chunks
    text = "A supported complete sentence with necessary conditions. " * 10
    parts = learning.split_for_recovery(dict(topic_index=0, heading="Topic", chunks=[dict(id="c1", text=text)]))
    assert " ".join(" ".join(p["chunks"][0]["text"] for p in parts).split()) == " ".join(text.split())
    assert not learning.split_for_recovery(dict(pieces[0], recovery_depth=2))


def test_repetition_detection_checks_new_information_not_answer_length(monkeypatch):
    sentence = "The coordinate system describes the position of a sound source relative to the listener's head."
    assert gen.repeats_unsupported_sentence((sentence+" ")*4, sentence)
    assert not gen.repeats_unsupported_sentence((sentence+" ")*3, (sentence+" ")*3)
    unique = " ".join(f"Distinct source fact {i} describes a different necessary condition for the coordinate transformation." for i in range(80))
    assert len(unique) > 6000 and not gen.repeats_unsupported_sentence(unique, unique)
    event = dict(message=dict(content=json.dumps(dict(answer=(sentence+" ")*4, chunk_ids=["c1"]))), done=True)
    calls = mock_stream(monkeypatch, [[event]])
    with pytest.raises(gen.GenerationError) as error:
        gen.generate(gen.Answer, "Explain", [dict(id="c1", text=sentence)], on_progress=lambda _:None)
    assert error.value.code == "repetitive_output" and len(calls) == 1


@pytest.mark.parametrize("failure_code", ["repetitive_output", "output_limit"])
def test_unrecoverable_model_draft_falls_back_to_all_pdf_information(monkeypatch, failure_code):
    def repeated(*args, **kwargs):
        raise gen.GenerationError("model cannot complete", code=failure_code)
    monkeypatch.setattr(gen, "generate", repeated)
    text = "Example\nA head-attached coordinate system measures the position of a sound source. Cartesian coordinates use the triad (x, y, z). Spherical coordinates express that same position differently."
    chunk = dict(id="c1", text=text, heading="Coordinates", page=4)
    result = learning.render_part(dict(topic_index=0, heading="Coordinates", chunks=[chunk], expanded=False), "easy")
    assert result["explanation"] == text and result["source_fallback"]
    assert result["sources"] == [chunk] and result["processed_chunk_ids"] == ["c1"]
    assert result["focus_text"] == "" and not result["supplements"]


def test_complete_structured_answer_at_token_boundary_needs_no_retry(monkeypatch):
    calls = mock_stream(monkeypatch, [[dict(message=dict(content=json.dumps(dict(answer="Find follows parent links to the root.", chunk_ids=["c1"]))), done=True, done_reason="length")]])
    result = gen.generate(gen.Answer, "Explain Find", [dict(id="c1", text="Find follows parent links to the root.")], on_progress=lambda _: None)
    assert result.answer == "Find follows parent links to the root." and len(calls) == 1


@pytest.mark.parametrize("level", learning.LEVELS)
def test_initial_pdf_lesson_keeps_a_long_supported_explanation(monkeypatch, level):
    explanation = "Binary search requires sorted input and halves the remaining interval at every comparison. " * 15
    schema, field, *_ = learning.FORMATS[level]
    options = []
    def generate(*args, **kwargs):
        options.append(kwargs)
        task = args[1]
        assert "Completeness takes priority over brevity" in task
        assert "Do not defer essential information" in task
        return schema(explanation=explanation.strip(), chunk_ids=["c1"], supplements=[], **{field: "The input must be sorted before binary search."})
    monkeypatch.setattr(gen, "generate", generate)
    chunk = dict(id="c1", heading="Binary search", page=1, text=explanation)
    result = learning.render_part(dict(topic_index=0, heading="Binary search", chunks=[chunk], expanded=False), level)
    assert result["explanation"] == explanation.strip()
    assert result["sources"][0]["text"] == explanation
    assert options[0]["max_output"] == gen.mode_budget(level)


@pytest.mark.parametrize("events,error", [
    ([{"message": {"content": '{"answer":"Wrong citation","chunk_ids":["outside"]}'}, "done": True}], "unknown source"),
    ([{"message": {"content": "invalid JSON"}, "done": True}], "invalid structured"),
    ([{"message": {"content": '{"answer":"Incomplete'}}], "interrupted"),
    ([{"error": "runner failed"}], "could not complete"),
])
def test_invalid_streams_never_finish_successfully(monkeypatch, events, error):
    mock_stream(monkeypatch, [events])
    with pytest.raises(gen.GenerationError, match=error):
        gen.generate(gen.Answer, "Explain", [dict(id="c1", text="PDF evidence")], on_progress=lambda _: None)


def test_persistent_cache_restart_expiry_corruption_and_disk_bound(tmp_path, monkeypatch):
    now = [100.]
    monkeypatch.setattr("web_learning.time.time", lambda: now[0])
    cache = TTLCache(2, tmp_path)
    cache.put(("document", "module", "easy", "v1"), {"valid": True}, 20)
    restarted = TTLCache(2, tmp_path)
    assert restarted.get(("document", "module", "easy", "v1")) == {"valid": True}
    assert restarted.get(("document", "module", "easy", "v2")) is None
    now[0] += 21
    assert restarted.get(("document", "module", "easy", "v1")) is None
    cache.put("one", 1, 10)
    cache.file("one").write_text("broken")
    assert TTLCache(2, tmp_path).get("one") is None
    for i in range(5):
        cache.put(i, i, 10)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_bounded_serial_queue_deduplicates_and_recovers(monkeypatch):
    monkeypatch.setenv("GENERATION_QUEUE_SIZE", "1")
    entered, release = Event(), Event()
    def block():
        entered.set()
        assert release.wait(3)
    with LessonExecutor() as queue:
        queue.submit_key("active", 1, block)
        assert entered.wait(1)
        try:
            waiting = queue.submit_key("waiting", 1, lambda: "once")
            assert queue.submit_key("waiting", 1, lambda: "twice") is waiting
            with pytest.raises(RuntimeError, match="queue is full"):
                queue.submit_key("overflow", 1, lambda: None)
        finally:
            release.set()
        assert waiting.result(2) == "once"
        assert queue.submit_key("recovery", 1, lambda: "ok").result(2) == "ok"


def test_pdf_content_and_generation_configuration_invalidate_disk_cache(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    doc = "00000000-0000-0000-0000-000000000001"
    path = tmp_path/doc
    path.mkdir()
    (path/"meta.json").write_text("{}")
    module = dict(module_id="m1", title="Find", topics=[dict(title="Find", chunk_ids=["c1"])])
    (path/"knowledge.json").write_text(json.dumps(dict(modules=[module])))
    (path/"chunks.json").write_text(json.dumps([dict(id="c1", text="Find follows parents.")]))
    version = main.lesson_snapshot(doc, "m1", "easy")[2]
    monkeypatch.setenv("LESSON_EASY_TOKENS", "351")
    assert main.lesson_snapshot(doc, "m1", "easy")[2] != version
    version = main.lesson_snapshot(doc, "m1", "easy")[2]
    (path/"chunks.json").write_text(json.dumps([dict(id="c1", text="Find follows roots.")]))
    assert main.lesson_snapshot(doc, "m1", "easy")[2] != version


def test_pdf_ndjson_delivers_draft_before_validated_completion(tmp_path, monkeypatch):
    import time
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    doc = "00000000-0000-0000-0000-000000000002"
    path = tmp_path/doc
    path.mkdir()
    (path/"meta.json").write_text(json.dumps(dict(id=doc, status="ready", created=1)))
    module = dict(module_id="m1", title="Find", topics=[dict(title="Find", chunk_ids=["c1"])])
    (path/"knowledge.json").write_text(json.dumps(dict(modules=[module])))
    chunk = dict(id="c1", module_id="m1", text="Find follows parents.", page=1, heading="Find")
    (path/"chunks.json").write_text(json.dumps([chunk]))
    calls = []
    profiles = []
    def render(part, level, on_progress):
        calls.append(level)
        profiles.append(part["expanded"])
        on_progress(dict(draft=dict(explanation="Find follows parents."), timings=dict(first_text_seconds=.01)))
        time.sleep(.35)  # Span two server flush intervals.
        return dict(topic_index=0, heading="Find", explanation="Find follows parents.",
                    sources=[chunk], supplements=[], processed_chunk_ids=["c1"])
    monkeypatch.setattr(main.learning, "render_part", render)
    route = f"/api/documents/{doc}/modules/m1/lessons/easy"
    with TestClient(main.app) as client:
        assert client.post(route).status_code == 202
        client.post(route)  # Reconnect/double-click shares the in-flight job.
        response = client.get(route+"/stream")
        assert response.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response.text.splitlines()]
        assert any(event.get("draft", {}).get("explanation") for event in events[:-1])
        assert events[-1]["status"] == "ready" and "draft" not in events[-1]
        assert events[-1]["parts"][0]["sources"][0]["id"] == "c1"
        assert calls == ["easy"]
        brief_version = events[-1]["version"]
        assert not events[-1]["expanded"]
        # Detailed output is explicitly requested and stored separately.
        assert client.post(route+"?expanded=true").status_code == 202
        detailed = client.get(route+"/stream?expanded=true")
        full = json.loads(detailed.text.splitlines()[-1])
        assert full["status"] == "ready" and full["expanded"]
        assert full["version"] != brief_version and profiles == [False, True]
        assert client.get(route).json()["version"] == brief_version
        client.post(route)
        client.post(route+"?expanded=true")
        assert calls == ["easy", "easy"]
        # A valid earlier full lesson can satisfy a first concise request.
        main.lesson_snapshot(doc, "m1", "easy")[3].unlink()
        reused = client.post(route).json()
        assert reused["status"] == "ready" and reused["version"] == brief_version
        assert calls == ["easy", "easy"]


def test_saved_length_failure_recovers_sections_and_keeps_completed_work_after_interruption(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    doc = "00000000-0000-0000-0000-000000000009"
    directory = tmp_path/doc
    directory.mkdir()
    chunks = [dict(id=f"c{i}", module_id="m1", heading=f"Section {i}", page=i, text=f"Complete supported source {i}.") for i in range(1, 5)]
    module = dict(module_id="m1", title="Topic", topics=[dict(title="Topic", chunk_ids=[c["id"] for c in chunks])])
    (directory/"meta.json").write_text(json.dumps(dict(id=doc, status="ready", created=1)))
    (directory/"knowledge.json").write_text(json.dumps(dict(modules=[module])))
    (directory/"chunks.json").write_text(json.dumps(chunks))
    planned = [dict(topic_index=0, heading=c["heading"], chunks=[c]) for c in chunks[:2]]
    planned.append(dict(topic_index=0, heading="Remaining", chunks=chunks[2:]))
    monkeypatch.setattr(main.learning, "plan", lambda *a: planned)
    def result(part):
        return dict(topic_index=0, heading=part["heading"], processed_chunk_ids=[c["id"] for c in part["chunks"]],
                    explanation="Complete explanation.", sources=part["chunks"], supplements=[])
    calls = []
    fail = [True]
    def render(part, level, on_progress):
        ids = [c["id"] for c in part["chunks"]]
        calls.append(ids)
        assert part["resume_from_limit"] and part["automatic_section_recovery"]
        if ids == ["c4"] and fail[0]:
            raise gen.GenerationError("network interruption", 504)
        return result(part)
    monkeypatch.setattr(main.learning, "render_part", render)
    route = f"/api/documents/{doc}/modules/m1/lessons/easy"
    with TestClient(main.app) as client:
        _, selected, version, file = main.lesson_snapshot(doc, "m1", "easy")
        state = main.lesson_state(selected, "easy", version, file)
        state.update(status="failed", error="This section reached its length limit. Resume with a larger mode token budget.",
                     parts=[result(part) for part in planned[:2]], total=3)
        file.parent.mkdir()
        main.save(file, state)
        accepted = client.post(route).json()
        assert len(accepted["parts"]) == 2 and accepted["recovering"]
        main.app.state.lessons.submit(lambda: None).result(5)
        interrupted = client.get(route).json()
        assert interrupted["status"] == "failed" and len(interrupted["parts"]) == 3
        assert calls == [["c3"], ["c4"]]
        assert interrupted["recovery_plan"] and interrupted["total"] == 4
        fail[0] = False
        client.post(route)
        main.app.state.lessons.submit(lambda: None).result(5)
        completed = client.get(route).json()
        assert completed["status"] == "ready" and calls == [["c3"], ["c4"], ["c4"]]
        assert [source["id"] for part in completed["parts"] for source in part["sources"]] == [c["id"] for c in chunks]
        assert [source["text"] for part in completed["parts"] for source in part["sources"]] == [c["text"] for c in chunks]
        assert not main.lesson_jobs
