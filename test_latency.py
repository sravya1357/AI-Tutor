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


def test_length_limit_resumes_json_once_and_keeps_citations(monkeypatch):
    monkeypatch.setenv("OLLAMA_MAX_CONTINUATIONS", "1")
    calls = mock_stream(monkeypatch, [
        [{"message": {"content": '{"answer":"Find follows'}, "done": True, "done_reason": "length", "eval_count": 10}],
        [{"message": {"content": ' parents.","chunk_ids":["c1"]}'}, "done": True, "done_reason": "stop", "eval_count": 8}],
    ])
    updates = []
    result = gen.generate(gen.Answer, "Explain", [dict(id="c1", text="Find follows parents.")], on_progress=updates.append)
    assert result.answer == "Find follows parents."
    assert len(calls) == 2 and calls[1]["messages"][-1]["content"].endswith('{"answer":"Find follows')
    assert updates[-1]["timings"]["continuations"] == 1
    assert updates[-1]["timings"]["output_tokens"] == 18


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
