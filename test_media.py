"""Offline regressions for shared content, media recovery and exports."""
import copy
import json
import time
import wave
from threading import Event, Lock, RLock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import main
import media_learning as media
from lesson_queue import LessonExecutor


REAL_TEACHING_SCRIPT = media.teaching_script
REAL_VERIFY_VOICE = media.PiperSpeech.verify


@pytest.fixture(autouse=True)
def offline_audio_scripts(monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATION_BACKEND', 'qwen')
    # Media lifecycle tests use deterministic narration and fake voice verification.
    # Actual model/voice measurements run separately against installed assets.
    def script(batch, language, level, title):
        prefix = {"en": "", "hi": "आइए समझते हैं। ", "te": "ఇప్పుడు అర్థం చేసుకుందాం. "}[language]
        return media.TeachingScript(segments=[media.NarrationSegment(id=s["id"], text=prefix+s["text"]) for s in batch], chunk_ids=[s["id"] for s in batch])
    monkeypatch.setattr(media, "teaching_script", script)
    monkeypatch.setattr(media.PiperSpeech, "verify", lambda *args: None)


def lesson():
    return dict(version="pdf-v1", title="Performance of Find Algorithm", status="ready", parts=[dict(
        heading="Union-Find", focus_text="Find follows parent pointers to the representative root.",
        explanation="Path compression shortens future traversals. With union by rank and path compression, the amortized cost is O(alpha(n)).",
        sources=[dict(id="c1", page=2, heading="Find", text="Original PDF")],
        supplements=[dict(kind="analogy", text="Imagine shortening a route to a central office.")])])


def fake_speech(text, language, target):
    with target.open("wb") as stream, wave.open(stream, "wb") as output:
        output.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * 2205)


def wait(service, kind, language="en", statuses=("ready", "failed", "paused")):
    for _ in range(300):
        state = service.get("doc", "find", "easy", kind, language=language)
        if state["status"] in statuses:
            return state
        time.sleep(.01)
    pytest.fail("Media preparation did not finish")


def test_shared_content_preserves_every_sentence_and_source():
    saved = lesson()
    words = " ".join(text for _, text, _ in media.lesson_sections(saved))
    spoken = " ".join(s["text"] for s in media.transcript(saved))
    assert spoken == words
    deck = media.build_deck(saved)
    assert " ".join(b["text"] for s in deck["slides"] for b in s["blocks"]) == words
    assert all(s["sources"][0]["id"] == "c1" for s in deck["slides"])
    assert "narration" not in json.dumps(deck)
    assert len(deck["slides"]) == 1
    assert len(deck["slides"][0]["blocks"]) > 1
    long = copy.deepcopy(saved)
    long["parts"][0]["explanation"] = " ".join(f"Fact {n} is retained." for n in range(150))
    result = media.build_deck(long)
    assert len(result["slides"]) > len(deck["slides"])
    assert all(f"Fact {n} is retained." in json.dumps(result) for n in range(150))


def test_short_sections_are_grouped_in_order_with_their_references():
    saved = dict(lesson(), parts=[
        dict(heading="Key idea", explanation="Find locates the root.", sources=[dict(id="c1", page=1, heading="Find")]),
        dict(heading="Example", explanation="Path compression shortens future paths.", sources=[dict(id="c2", page=2, heading="Compression")]),
    ])
    deck = media.build_deck(saved)
    assert len(deck["slides"]) == 1
    slide = deck["slides"][0]
    assert [b["text"] for b in slide["blocks"]] == [p["explanation"] for p in saved["parts"]]
    assert all(p["heading"] in slide["title"] for p in saved["parts"])
    assert {s["id"] for s in slide["sources"]} == {"c1", "c2"}


def test_slide_layout_revision_does_not_invalidate_audio_or_text(tmp_path, monkeypatch):
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, lesson(), "parent"), lambda *args: None, RLock())
        audio = service.get("doc", "find", "easy", "audio")["id"]
        slides = service.get("doc", "find", "easy", "slides")["id"]
        monkeypatch.setattr(media, "SLIDE_CONTENT_REVISION", media.SLIDE_CONTENT_REVISION + 1)
        assert service.get("doc", "find", "easy", "audio")["id"] == audio
        assert service.get("doc", "find", "easy", "slides")["id"] != slides


def test_pptx_formats_emphasis_and_inline_code_without_changing_code_blocks(tmp_path):
    deck = dict(title="Find", slides=[dict(title="Find", notes="Original notes", sources=[], blocks=[
        dict(kind="text", text="**Find** follows `parent[x]` until the root."),
        dict(kind="code", text="x = a ** 2"),
    ])])
    target = tmp_path / "formatted.pptx"
    media.export_pptx(deck, target)
    from pptx import Presentation
    presentation = Presentation(target)
    paragraphs = [p for shape in presentation.slides[0].shapes if shape.has_text_frame for p in shape.text_frame.paragraphs]
    explanation = next(p for p in paragraphs if "follows" in p.text)
    assert explanation.text == "Find follows parent[x] until the root."
    assert next(r for r in explanation.runs if r.text == "Find").font.bold
    assert next(r for r in explanation.runs if r.text == "parent[x]").font.name == "Consolas"
    assert any(p.text == "x = a ** 2" for p in paragraphs)


def test_piper_writer_does_not_insert_extra_silence_between_sentences(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from piper_tts import AudioChunk, PiperVoice
    monkeypatch.setenv("PIPER_VOICE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPER_VOICE_EN", "test-en")
    voice = media.PiperSpeech()
    model = voice.path("en")
    model.write_bytes(b"test")
    model.with_suffix(".onnx.json").write_text("{}")
    # Use Piper's actual WAV writer with deterministic model output: two
    # 100 ms speech chunks must remain 200 ms, with no added 150 ms pause.
    chunk = AudioChunk(sample_rate=22050, sample_width=2, sample_channels=1,
                       audio_float_array=np.full(2205, .2, dtype=np.float32), phonemes=[], phoneme_ids=[])
    class Voice:
        config = SimpleNamespace(sample_rate=22050)
        synthesize_wav = PiperVoice.synthesize_wav
        def synthesize(self, *args, **kwargs):
            return iter([chunk, chunk])
    voice.voice, voice.version = Voice(), voice.identity("en")
    target = tmp_path / "continuous.wav"
    voice.synthesize("First sentence. Second sentence.", "en", target)
    assert media.wav_duration(target) == pytest.approx(.2)


def test_real_arrow_diagrams_only_and_code_preserved():
    saved = lesson()
    saved["parts"][0].update(focus_text="Node → Parent → Root", explanation="```python\n" + "\n".join(f"x = {i}" for i in range(30)) + "\n```")
    deck = media.build_deck(saved)
    assert deck["slides"][0]["diagram"] == ["Node", "Parent", "Root"]
    codes = "\n".join(b["text"] for s in deck["slides"] for b in s["blocks"] if b["kind"] == "code")
    assert codes == "\n".join(f"x = {i}" for i in range(30))


def test_audio_dedup_restart_and_precise_cache_invalidation(tmp_path, monkeypatch):
    saved, calls = lesson(), []
    def speech(text, language, target):
        calls.append((text, language))
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", lambda self, *args: speech(*args))
    context = lambda *args: (tmp_path, saved, "parent-lesson")
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        one = service.prepare("doc", "find", "easy", "audio")
        assert service.prepare("doc", "find", "easy", "audio")["id"] == one["id"]
        ready = wait(service, "audio")
        assert ready["status"] == "ready" and len(calls) == len(ready["sentences"])
        directory = tmp_path / "media" / ready["id"]
        assert media.wav_duration(directory / "lesson.wav") == pytest.approx(ready["duration"])
        assert [s["start"] for s in ready["sentences"]] == pytest.approx([n*.1 for n in range(len(calls))])
        restored = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        assert restored.prepare("doc", "find", "easy", "audio")["cached"]
        assert len(calls) == len(ready["sentences"])
        (directory / "0.wav").unlink()
        assert restored.prepare("doc", "find", "easy", "audio")["status"] == "queued"
        assert wait(restored, "audio")["status"] == "ready"
        assert len(calls) == len(ready["sentences"])  # repair from the validated shared WAV cache
        saved["parts"][0]["explanation"] += " Additional verified detail."
        assert restored.get("doc", "find", "easy", "audio")["id"] != ready["id"]
        assert restored.get("doc", "find", "expert", "audio")["id"] != ready["id"]
        assert restored.get("doc", "find", "easy", "audio", expanded=True)["id"] != ready["id"]


def test_failure_retry_reuses_completed_audio(tmp_path, monkeypatch):
    saved, calls = lesson(), []
    def speech(self, text, language, target):
        calls.append(text)
        if len(calls) == 2:
            raise ValueError("Voice failed")
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), lambda *args: None, RLock())
        service.prepare("doc", "find", "easy", "audio")
        failed = wait(service, "audio")
        assert failed["status"] == "failed" and failed["sentences"][0]["duration"]
        service.prepare("doc", "find", "easy", "audio")
        assert wait(service, "audio")["status"] == "ready"
        assert calls.count(calls[0]) == 1


def test_audio_appends_validated_sections_without_restarting_or_repeating(tmp_path, monkeypatch):
    saved = dict(lesson(), status="generating", total=2, draft={"explanation": "Never read this unvalidated draft."})
    calls = []
    def speech(self, text, language, target):
        calls.append(text)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), lambda *args: None, RLock())
        service.prepare("doc", "find", "easy", "audio")
        first = wait(service, "audio", statuses=("waiting_sections", "failed"))
        assert first["status"] == "waiting_sections" and not first["source_complete"]
        assert first["completed_sections"] == 1 and first["completed_sentences"] > 0
        directory = tmp_path / "media" / first["id"]
        original = (directory / "0.wav").read_bytes()
        initial_calls = list(calls)
        assert not (directory / "lesson.wav").exists()
        assert all("unvalidated" not in text for text in calls)
        saved["parts"].append(dict(heading="Second section", explanation="Later queries follow the shortened path.", sources=[], supplements=[]))
        service.lesson_updated("doc", "find", "easy", False)
        second = wait(service, "audio", statuses=("waiting_sections", "failed"))
        assert second["id"] == first["id"] and second["status"] == "waiting_sections"
        assert len(second["sentences"]) > len(first["sentences"])
        assert calls[:len(initial_calls)] == initial_calls
        assert len(calls) == len(second["sentences"])
        assert (directory / "0.wav").read_bytes() == original
        saved["status"] = "ready"
        service.lesson_updated("doc", "find", "easy", False)
        complete = wait(service, "audio")
        assert complete["status"] == "ready" and complete["id"] == first["id"]
        assert len(calls) == len(complete["sentences"])
        assert media.wav_duration(directory / "lesson.wav") == pytest.approx(len(calls)*.1)


def test_partial_audio_restart_and_changed_section_invalidation(tmp_path, monkeypatch):
    saved = dict(lesson(), status="generating", total=3)
    calls = []
    def speech(self, text, language, target):
        calls.append(text)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    context = lambda *args: (tmp_path, saved, "parent")
    with LessonExecutor() as queue:
        original = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        original.prepare("doc", "find", "easy", "audio")
        first = wait(original, "audio", statuses=("waiting_sections", "failed"))
        count = len(calls)
        resumed = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        resumed.prepare("doc", "find", "easy", "audio")
        restored = wait(resumed, "audio", statuses=("waiting_sections", "failed"))
        assert restored["id"] == first["id"] and len(calls) == count
        saved["parts"].append(dict(heading="New section", explanation="This section is ready.", sources=[], supplements=[]))
        resumed.lesson_updated("doc", "find", "easy", False)
        appended = wait(resumed, "audio", statuses=("waiting_sections", "failed"))
        assert appended["id"] == first["id"]
        saved["parts"][-1]["explanation"] = "This section has been replaced."
        assert resumed.get("doc", "find", "easy", "audio")["id"] != appended["id"]


def test_cancel_before_first_section_prevents_late_audio_generation(tmp_path, monkeypatch):
    saved = dict(lesson(), status="generating", parts=[], total=2)
    calls = []
    monkeypatch.setattr(media.PiperSpeech, "synthesize", lambda *args: calls.append(1))
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), lambda *args: None, RLock())
        assert service.prepare("doc", "find", "easy", "audio", owner="view")["status"] == "waiting_lesson"
        service.pause("doc", "find", "easy", "audio", owner="view")
        saved["parts"] = lesson()["parts"]
        service.lesson_updated("doc", "find", "easy", False)
        queue.submit(lambda: None).result(3)
        assert not calls and not service.jobs


def test_waiting_lesson_never_runs_retrieval_or_media(tmp_path):
    saved, calls = dict(lesson(), status="generating", total=4), []
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), lambda *args: calls.append(1), RLock())
        assert service.get("doc", "find", "easy", "slides")["status"] == "waiting_lesson"
        assert service.get("doc", "find", "easy", "slides")["completed_sections"] == 1
        assert service.get("doc", "find", "easy", "slides")["total_sections"] == 4
        assert not calls
        assert service.prepare("doc", "find", "easy", "slides")["status"] == "waiting_lesson"
        assert calls == [1] and not service.jobs


def test_slides_from_saved_lesson_do_not_wait_for_active_model(tmp_path):
    entered, release = Event(), Event()
    inference = Lock()
    def active_model():
        with inference:
            entered.set()
            assert release.wait(3)
    with LessonExecutor() as queue:
        running = queue.submit(active_model)
        assert entered.wait(2)
        service = media.MediaLessons(queue, inference, lambda *args: (tmp_path, lesson(), "parent"), lambda *args: None, RLock())
        try:
            state = service.prepare("doc", "find", "easy", "slides")
            assert state["status"] == "ready" and state["deck"]["slides"]
            assert not running.done() and not service.jobs
            assert inference.locked()
        finally:
            release.set()


def test_immediate_lesson_cache_reuse_prepares_slides_without_polling(tmp_path):
    saved = dict(lesson(), status="idle")
    def reuse(*args):
        saved["status"] = "ready"
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), reuse, RLock())
        assert service.prepare("doc", "find", "easy", "slides")["status"] == "ready"


def test_pause_stops_at_sentence_boundary_and_reopens_without_repeating(tmp_path, monkeypatch):
    entered, release, calls = Event(), Event(), []
    def speech(self, text, language, target):
        calls.append(text)
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, lesson(), "parent"), lambda *args: None, RLock())
        service.prepare("doc", "find", "easy", "audio")
        try:
            assert entered.wait(2)
            service.pause("doc", "find", "easy", "audio")
        finally:
            release.set()
        assert wait(service, "audio")["status"] == "paused" and len(calls) == 1
        service.prepare("doc", "find", "easy", "audio")
        assert wait(service, "audio")["status"] == "ready"
        assert calls.count(calls[0]) == 1


def test_document_removal_during_speech_does_not_recreate_folder(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    root = tmp_path / "document"
    root.mkdir()
    def context(*args):
        if not root.exists():
            raise ValueError("Document removed")
        return root, lesson(), "parent"
    def speech(self, text, language, target):
        entered.set()
        assert release.wait(3)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        service.prepare("doc", "find", "easy", "audio")
        try:
            assert entered.wait(2)
            root.rename(tmp_path / "archived")
        finally:
            release.set()
        queue.submit(lambda: None).result(3)
        assert not root.exists() and not service.jobs


def test_direct_script_one_call_native_language_technical_anchors(monkeypatch):
    calls = []
    batch = [dict(id="0", text="DSU uses O(n) space for 15 nodes.")]
    def generate(schema, task, chunks, **kwargs):
        calls.append((task, chunks, kwargs))
        return schema(segments=[dict(id="0", text="DSU में 15 nodes के लिए O(n) space लगता है।")], chunk_ids=["0"])
    monkeypatch.setattr(media.gen, "generate", generate)
    result = REAL_TEACHING_SCRIPT(batch, "hi", "expert", "Union-Find")
    assert "DSU" in result.segments[0].text and len(calls) == 1
    assert "expert" in calls[0][0] and "Hindi" in calls[0][0]
    assert "back-translation" not in calls[0][0]
    assert calls[0][2]["require_full_context"] is True


def test_direct_narration_payload_disables_thinking():
    payload, _ = media.gen.request_payload(media.TeachingScript, "Teach directly in Telugu", [{"id": "0", "text": "Find follows parents."}],
        system_instruction="Teach in Telugu. Return JSON only.")
    assert payload["think"] is False
    assert payload["format"]["properties"]["chunk_ids"]["items"]["enum"] == ["0"]


@pytest.mark.parametrize("text,ids", [
    ("Wrong language", ["0"]),
    ("DSU లో 16 nodes కి O(n) space అవసరం.", ["0"]),
    ("ఈ పద్ధతికి స్థలం అవసరం.", ["0"]),
    ("DSU లో 15 nodes కి O(n) space అవసరం.", ["other"]),
])
def test_script_rejects_wrong_language_numbers_terms_and_sources(text, ids):
    result = media.TeachingScript(segments=[dict(id="0", text=text)], chunk_ids=ids)
    with pytest.raises(ValueError):
        media.validate_script(result, [dict(id="0", text="DSU uses O(n) space for 15 nodes.")], "te")


def test_old_view_cleanup_does_not_pause_reopened_artifact(tmp_path):
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, lesson(), "parent"), lambda *args: None, RLock())
        state = service.prepare("doc", "find", "easy", "slides", owner="new-view")
        service.pause("doc", "find", "easy", "slides", owner="old-view")
        assert service.focus_id == state["id"]
        assert wait(service, "slides")["status"] == "ready"


def test_queue_child_group_does_not_pause_parent_or_deadlock():
    entered, release, calls = Event(), Event(), []
    with LessonExecutor() as queue:
        queue.submit(lambda: (entered.set(), release.wait(3)))
        assert entered.wait(2)
        queue.submit_key("unselected", 1, calls.append, "other")
        queue.submit_key("audio-child", 1, calls.append, "audio", focus_group="lesson")
        queue.prioritize("lesson")
        assert queue.focus == "lesson"
        release.set()
        queue.submit(lambda: None).result(3)
    assert calls == ["audio", "other"]


def test_silent_slides_exports_and_corrupt_cache_repair(tmp_path):
    saved = lesson()
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, saved, "parent"), lambda *args: None, RLock())
        service.prepare("doc", "find", "easy", "slides")
        ready = wait(service, "slides")
        directory = tmp_path / "media" / ready["id"]
        pptx = media.export_artifact(directory, ready, "pptx")
        from pptx import Presentation
        deck = Presentation(pptx)
        assert len(deck.slides) == len(ready["deck"]["slides"])
        assert "PDF page 2" in deck.slides[0].notes_slide.notes_text_frame.text
        from pptx.enum.text import PP_ALIGN
        for index, slide in enumerate(deck.slides, 1):
            visible = " ".join(shape.text for shape in slide.shapes if shape.has_text_frame)
            assert "PDF page" not in visible
            assert slide.shapes[-1].text == str(index)
            assert slide.shapes[-1].text_frame.paragraphs[0].alignment == PP_ALIGN.CENTER
            item = ready["deck"]["slides"][index-1]
            assert all(point["detail"] in visible for point in item["points"])
            assert all(block["text"] in slide.notes_slide.notes_text_frame.text for block in item["blocks"])
        archive = media.export_artifact(directory, ready, "zip")
        import zipfile
        with zipfile.ZipFile(archive) as bundle:
            assert set(bundle.namelist()) == {"manifest.json", "deck.json", "lesson.pptx"}
        # Existing exports are upgraded independently of lesson/deck caches.
        (directory / "presentation-export.json").write_text('{"revision":1}')
        pptx.write_bytes(b"old presentation")
        updated = media.export_artifact(directory, ready, "zip")
        with zipfile.ZipFile(updated) as bundle:
            assert bundle.read("lesson.pptx")[:2] == b"PK"
        assert media.read(directory / "presentation-export.json")["revision"] == media.PRESENTATION_EXPORT_REVISION
        (directory / "deck.json").write_text("broken")
        assert service.get("doc", "find", "easy", "slides")["status"] == "paused"
        service.prepare("doc", "find", "easy", "slides")
        assert wait(service, "slides")["status"] == "ready"
        (directory / "manifest.json").write_text('["invalid"]')
        assert service.get("doc", "find", "easy", "slides")["status"] == "idle"
        service.prepare("doc", "find", "easy", "slides")
        assert wait(service, "slides")["status"] == "ready"


def seed(root, doc):
    directory = root / str(doc)
    directory.mkdir()
    saved = lesson()
    main.save(directory / "meta.json", dict(id=str(doc), name="find.pdf", status="ready", pages=2, modules=1, topics=1, chunks=1))
    main.save(directory / "chunks.json", [dict(id="c1", text="Find follows parents.", page=2, heading="Find", module_id="find")])
    main.save(directory / "knowledge.json", dict(modules=[dict(module_id="find", title=saved["title"], topics=[dict(title="Find", chunk_ids=["c1"])])]))
    _, module, version, file = main.lesson_snapshot(doc, "find", "easy")
    file.parent.mkdir()
    main.save(file, dict(saved, version=version))
    return saved


def test_media_api_ranges_exports_and_invalid_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", lambda self, *args: fake_speech(*args))
    doc = uuid4()
    seed(tmp_path, doc)
    with TestClient(main.app) as client:
        route = f"/api/documents/{doc}/modules/find/media/audio/easy"
        assert client.get(route).json()["status"] == "idle"
        assert client.post(route).status_code == 202
        for _ in range(200):
            state = client.get(route).json()
            if state["status"] == "ready":
                break
            time.sleep(.01)
        assert state["status"] == "ready"
        base = f"/api/documents/{doc}/media/{state['id']}/"
        response = client.get(base + "lesson.wav", headers={"Range": "bytes=0-43"})
        assert response.status_code == 206 and len(response.content) == 44
        transcript = client.get(base + "transcript.txt").text
        assert "Path compression" in transcript and "\n" not in transcript
        assert "PDF page" not in transcript
        assert client.get(base + "materials.zip").is_success
        assert client.get(base + "lesson.pptx").status_code == 404
        assert client.get(base + "secret.env").status_code == 404
        assert client.post(route + "?language=xx").status_code == 422
        assert client.get(f"/api/documents/{uuid4()}/modules/find/media/audio/easy").status_code == 404


def test_first_audio_chunk_is_playable_while_later_chunks_are_generating(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    entered, release, calls = Event(), Event(), []
    def speech(self, text, language, target):
        calls.append(text)
        if len(calls) == 2:
            entered.set()
            assert release.wait(5)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    doc = uuid4()
    seed(tmp_path, doc)
    with TestClient(main.app) as client:
        route = f"/api/documents/{doc}/modules/find/media/audio/easy"
        client.post(route)
        try:
            assert entered.wait(3)
            state = client.get(route).json()
            assert state["status"] == "preparing" and state["completed_sentences"] == 1
            base = f"/api/documents/{doc}/media/{state['id']}/"
            first = client.get(base + "0.wav")
            assert first.is_success and first.content[:4] == b"RIFF"
            assert client.get(base + "1.wav").status_code == 404
            assert client.get(base + "lesson.wav").status_code == 404
        finally:
            release.set()
        for _ in range(200):
            if client.get(route).json()["status"] == "ready":
                break
            time.sleep(.01)
        assert client.get(base + "lesson.wav").is_success


def test_audio_starts_after_first_text_section_before_second_text_section_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    entered, release, order = Event(), Event(), []
    doc = uuid4()
    seed(tmp_path, doc)
    _, module, version, file = main.lesson_snapshot(doc, "find", "easy")
    main.save(file, dict(lesson(), version=version, status="idle", parts=[], total=0))
    def plan(module, chunks, level, retrieve):
        return [dict(topic_index=0, heading=heading, chunks=chunks) for heading in ("First section", "Second section")]
    def render(part, level, **kwargs):
        order.append(part["heading"])
        if part["heading"] == "Second section":
            entered.set()
            assert release.wait(5)
        return dict(topic_index=0, heading=part["heading"], explanation=part["heading"] + " is complete.",
                    processed_chunk_ids=[c["id"] for c in part["chunks"]], sources=part["chunks"], supplements=[])
    def speech(self, text, language, target):
        order.append("audio:" + text)
        fake_speech(text, language, target)
    monkeypatch.setattr(main.learning, "plan", plan)
    monkeypatch.setattr(main.learning, "render_part", render)
    monkeypatch.setattr(media.PiperSpeech, "synthesize", speech)
    with TestClient(main.app) as client:
        route = f"/api/documents/{doc}/modules/find/media/audio/easy"
        assert client.post(route).status_code == 202
        try:
            assert entered.wait(3)
            first = client.get(route).json()
            assert first["status"] == "waiting_sections" and first["completed_sections"] == 1
            assert first["completed_sentences"] == 1 and not first["source_complete"]
            assert order[:3] == ["First section", "audio:First section is complete.", "Second section"]
            chunk = f"/api/documents/{doc}/media/{first['id']}/0.wav"
            assert client.get(chunk).is_success
            assert client.get(f"/api/documents/{doc}/modules/find/lessons/easy").json()["status"] == "generating"
        finally:
            release.set()
        for _ in range(300):
            complete = client.get(route).json()
            if complete["status"] == "ready":
                break
            time.sleep(.01)
        assert complete["status"] == "ready" and complete["id"] == first["id"]
        assert len(complete["sentences"]) == 2


def test_visual_slides_compact_prose_and_preserve_conditions():
    from slide_content import point, illustration
    long = "A tactile device provides physical feedback through motors and actuators to communicate contact sensations while interacting with virtual objects and enables learners to explore simulated environments through touch and movement rather than relying entirely on visual information."
    card = point(dict(kind="text", text=long), 0)
    assert len(card["detail"].split()) <= 25
    assert card["evidence"] == long
    condition = "With union by rank and path compression, the amortized cost is O(alpha(n))."
    assert point(dict(kind="text", text=condition), 1)["detail"] == condition
    slide = dict(title="Find", notes="", sources=[], diagram=[])
    evidence = "Path compression redirects visited nodes' parent pointers to the root."
    assert illustration(slide, [point(dict(kind="text", text=evidence), 0)], [])["kind"] == "union_find"
    assert illustration(slide, [card], [])["kind"] == "concept_map"
    # A diagram from a neighboring slide must not be carried into unrelated content.
    slide["diagram"] = ["Node", "Parent", "Root"]
    assert illustration(slide, [card], [])["kind"] != "process"


def test_pdf_figure_crop_relevance_cache_and_pptx(tmp_path):
    import pymupdf
    from slide_content import pdf_figures, illustration, point
    document = pymupdf.open()
    page = document.new_page()
    page.draw_rect(pymupdf.Rect(150, 100, 400, 300), color=(0, .5, .3), fill=(.8, .9, .8))
    page.insert_text((100, 350), "Fig. 1 Tactile feedback mouse")
    document.save(tmp_path / "source.pdf")
    document.close()
    figures = pdf_figures(tmp_path, [1])
    assert len(figures) == 1
    figure = figures[0]
    assert figure["height"] < 842
    assert (tmp_path / "media" / "illustrations" / figure["asset"]).is_file()
    assert pdf_figures(tmp_path, [1]) == figures
    slide = dict(title="Tactile feedback", notes="", sources=[dict(page=1)], diagram=[])
    card = point(dict(kind="text", text="A tactile feedback mouse provides touch sensations."), 0)
    assert illustration(slide, [card], figures)["kind"] == "pdf"
    card2 = point(dict(kind="text", text="A tree represents parent pointers."), 0)
    assert illustration(dict(slide, title="Tree"), [card2], figures)["kind"] != "pdf"
    deck = dict(title="Tactile feedback", slides=[dict(slide, blocks=[dict(kind="text", text=card["evidence"])], notes=card["evidence"], layout="visual", points=[card], illustration=figure)])
    target = tmp_path / "visual.pptx"
    media.export_pptx(deck, target, tmp_path / "media" / "illustrations")
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    result = Presentation(target).slides[0]
    assert any(s.shape_type == MSO_SHAPE_TYPE.PICTURE for s in result.shapes)
    assert card["evidence"] in result.notes_slide.notes_text_frame.text
    assert figure["caption"] in result.notes_slide.notes_text_frame.text


def test_missing_image_placeholder_is_not_an_illustration(tmp_path):
    import pymupdf
    from slide_content import pdf_figures
    document = pymupdf.open()
    page = document.new_page()
    page.draw_rect(pymupdf.Rect(40, 40, 550, 440), fill=(.94, .94, .94), color=(.94, .94, .94))
    page.insert_text((290, 250), "!", fontsize=20)
    page.insert_text((80, 460), "Fig. 1 Missing device image")
    document.save(tmp_path / "source.pdf")
    document.close()
    assert pdf_figures(tmp_path, [1]) == []


def test_script_batch_reused_after_tts_failure_and_persistent_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(media, 'teaching_script', REAL_TEACHING_SCRIPT)
    calls = []
    def generate(schema, task, chunks, **kwargs):
        calls.append(chunks)
        return schema(segments=[dict(id=c['id'], text=c['text']) for c in chunks], chunk_ids=[c['id'] for c in chunks])
    monkeypatch.setattr(media.gen, 'generate', generate)
    failures = [True]
    def synthesize(self, text, language, target):
        if failures[0]:
            failures[0] = False
            raise ValueError('Temporary synthesis failure')
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, 'synthesize', synthesize)
    with LessonExecutor() as queue:
        context = lambda *args: (tmp_path, lesson(), 'parent')
        service = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        service.prepare('doc', 'find', 'easy', 'audio')
        failed = wait(service, 'audio')
        assert failed['status'] == 'failed' and len(calls) == 0
        service.prepare('doc', 'find', 'easy', 'audio')
        ready = wait(service, 'audio')
        assert ready['status'] == 'ready'
        assert len(calls) == 0  # English reads the saved lesson without another model call.
        restart = media.MediaLessons(queue, Lock(), context, lambda *args: None, RLock())
        assert restart.prepare('doc', 'find', 'easy', 'audio')['cached'] is True
        assert len(calls) == 0


@pytest.mark.parametrize('level', ['easy', 'intermediate', 'expert'])
def test_english_reads_every_source_in_order_without_model_rewrite(monkeypatch, level):
    monkeypatch.setattr(media.gen, 'generate', lambda *args, **kwargs: pytest.fail('English must not call Qwen'))
    batch = [dict(id='7', text='Find follows parent pointers to the root.'),
             dict(id='8', text='Path compression does not change set membership.'),
             dict(id='9', text='With union by rank, amortized cost is O(alpha(n)) for n elements.')]
    result = REAL_TEACHING_SCRIPT(batch, 'en', level, 'Performance of Find Algorithm')
    assert result.chunk_ids == [s['id'] for s in batch]
    assert [s.model_dump() for s in result.segments] == batch


def test_audio_transcript_removes_display_markup_before_generation():
    saved=lesson()
    saved['parts']=[dict(heading='Union List',focus_text='**Union List**: The Centre has exclusive authority over 100 subjects (originally 97).',
        explanation='# Worked example\n* Read the [official explanation](https://example.org/page/123).',
        supplements=[],sources=[])]
    text=' '.join(s['text'] for s in media.transcript(saved))
    assert 'Union List: The Centre has exclusive authority over 100 subjects (originally 97).' in text
    assert 'Worked example' in text and 'official explanation' in text
    assert '**' not in text and 'https://' not in text and '# ' not in text


@pytest.mark.parametrize('language,text',[
    ('en','* **Union List** covers 100 subjects (originally 97).'),
    ('hi','* **Union List** में 100 विषय हैं (मूल रूप से 97)।'),
    ('te','* **Union List** లో 100 అంశాలు ఉన్నాయి (మొదట 97).')])
def test_generated_formatting_is_normalized_without_losing_facts(language,text):
    batch=[dict(id='0',text='Union List covers 100 subjects (originally 97).')]
    result=media.validate_script(media.TeachingScript(segments=[dict(id='0',text=text)],chunk_ids=['0']),batch,language)
    assert '*' not in result.segments[0].text
    assert '100' in result.segments[0].text and '97' in result.segments[0].text


def test_narration_format_cleanup_preserves_code_and_rejects_reasoning():
    assert media.narration_text('```python\nx = a ** 2\n```')=='x = a ** 2'
    assert media.narration_text('Use `parent[x]` and O(alpha(n)).')=='Use parent[x] and O(alpha(n)).'
    batch=[dict(id='0',text='Find reaches the root.')]
    for text in ('<think>hidden reasoning</think> Find reaches the root.','TERM_1_X Find reaches the root.'):
        with pytest.raises(ValueError,match='non-spoken'):
            media.validate_script(media.TeachingScript(segments=[dict(id='0',text=text)],chunk_ids=['0']),batch,'en')


def test_narration_rejects_lost_arithmetic_operator_even_when_numbers_match():
    batch=[dict(id='0',text='Value = 10,000 / 2 * 1/100 = 50.')]
    result=media.TeachingScript(segments=[dict(id='0',text='Value = 10,000 / 2 * 1 100 = 50.')],chunk_ids=['0'])
    with pytest.raises(ValueError,match='terminology'):
        media.validate_script(result,batch,'en')


def test_invalid_script_not_saved_or_synthesized(tmp_path, monkeypatch):
    def invalid_script(batch, language, *args):
        return media.validate_script(media.TeachingScript(
            segments=[dict(id=s['id'], text='Unrelated narration') for s in batch],
            chunk_ids=[s['id'] for s in batch]), batch, language)
    monkeypatch.setattr(media, 'teaching_script', invalid_script)
    speech = []
    monkeypatch.setattr(media.PiperSpeech, 'synthesize', lambda *args: speech.append(args))
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, lesson(), 'parent'), lambda *args: None, RLock())
        service.prepare('doc', 'find', 'easy', 'audio')
        state = wait(service, 'audio')
        assert state['status'] == 'failed'
        assert not speech and not list((tmp_path/'media').glob('*/script-*.json'))


def test_audio_script_configuration_invalidates_audio_only(tmp_path, monkeypatch):
    with LessonExecutor() as queue:
        service = media.MediaLessons(queue, Lock(), lambda *args: (tmp_path, lesson(), 'parent'), lambda *args: None, RLock())
        audio = service.get('doc', 'find', 'easy', 'audio')['id']
        slides = service.get('doc', 'find', 'easy', 'slides')['id']
        monkeypatch.setenv('AUDIO_SCRIPT_OUTPUT_TOKENS', '800')
        assert service.get('doc', 'find', 'easy', 'audio')['id'] != audio
        assert service.get('doc', 'find', 'easy', 'slides')['id'] == slides


def test_native_repetition_is_rejected_even_with_technical_anchors():
    source = dict(id='0', text='Find follows parent pointers to the root.')
    repeated = 'Find parent pointers root గురించి ఇప్పుడు ఈ విషయాన్ని సులభంగా వివరంగా అర్థం చేసుకుందాం'
    result = media.TeachingScript(segments=[dict(id='0', text=repeated+'. '+repeated+'.')], chunk_ids=['0'])
    with pytest.raises(ValueError, match='repeated'):
        media.validate_script(result, [source], 'te')


def test_native_terms_are_allowed_without_an_english_draft():
    source = dict(id='0', text='Find follows parent pointers to the root.')
    result = media.TeachingScript(segments=[dict(id='0', text='Find సమయంలో parent pointers ని అనుసరిస్తూ root వరకు వెళ్తాం.')], chunk_ids=['0'])
    assert media.validate_script(result, [source], 'te') is result


def test_voice_preflight_checks_locale_and_real_wav_once(tmp_path, monkeypatch):
    monkeypatch.setattr(media.PiperSpeech, 'verify', REAL_VERIFY_VOICE)
    monkeypatch.setenv('PIPER_VOICE_DIR', str(tmp_path))
    monkeypatch.setenv('PIPER_VOICE_HI', 'test-hi')
    (tmp_path/'test-hi.onnx').write_bytes(b'fixture weights')
    (tmp_path/'test-hi.onnx.json').write_text('{"language":{"code":"hi_IN"}}')
    calls=[]
    def synthesize(self, text, language, target):
        calls.append(language)
        fake_speech(text, language, target)
    monkeypatch.setattr(media.PiperSpeech, 'synthesize', synthesize)
    engine=media.PiperSpeech()
    engine.verify('hi'); engine.verify('hi')
    assert calls == ['hi']
    (tmp_path/'test-hi.onnx.json').write_text('{"language":{"code":"te_IN"}}')
    with pytest.raises(ValueError, match='does not match'):
        engine.verify('hi')
    (tmp_path/'test-hi.onnx').unlink()
    with pytest.raises(ValueError, match='not installed'):
        engine.verify('hi')


@pytest.mark.parametrize('level', ['easy', 'intermediate', 'expert'])
@pytest.mark.parametrize('language,text', [
    ('en', 'DSU uses O(n) space for 15 nodes.'),
    ('hi', 'DSU में 15 nodes के लिए O(n) space लगता है।'),
    ('te', 'DSU లో 15 nodes కోసం O(n) space అవసరం.'),
])
def test_direct_script_modes_and_languages(level, language, text, monkeypatch):
    calls=[]
    def generate(schema, task, chunks, **options):
        calls.append((task, options))
        return schema(segments=[dict(id='0', text=text)], chunk_ids=['0'])
    monkeypatch.setattr(media.gen, 'generate', generate)
    result = REAL_TEACHING_SCRIPT([dict(id='0',text='DSU uses O(n) space for 15 nodes.')], language, level, 'Find')
    assert result.segments[0].text == text
    assert len(calls) == (0 if language == 'en' else 1)
    if language == 'en':
        return
    assert level in calls[0][0]
    assert bool(calls[0][1]['examples']) == (language == 'te')


def test_structured_narration_example_uses_script_schema():
    example=dict(segments=[dict(id='demo',text='sensor మార్పును గుర్తిస్తుంది.')],chunk_ids=['demo'])
    payload, _ = media.gen.request_payload(media.TeachingScript, 'Teach in Telugu', [dict(id='0',text='A sensor detects a change.')], examples=[('Example data',example)])
    assistant = [m for m in payload['messages'] if m['role']=='assistant'][0]
    assert json.loads(assistant['content']) == example
    assert payload['think'] is False


def test_valid_native_technical_transliteration_and_unexpected_script():
    result = media.TeachingScript(segments=[dict(id='0',text='Find द्वारा parent pointers के माध्यम से रूट तक पहुँचते हैं।')],chunk_ids=['0'])
    batch=[dict(id='0',text='Find follows parent pointers to the root.')]
    assert media.validate_script(result,batch,'hi') is result
    result.segments[0].text='Find parent pointers root 中文'
    with pytest.raises(ValueError,match='writing system'):
        media.validate_script(result,batch,'en')


def test_wrong_language_segment_corrected_once_without_repeating_valid_segments(monkeypatch):
    calls=[]
    batch=[dict(id='0',text='Find follows parent pointers to the root.'),
           dict(id='1',text='Path compression shortens future paths.')]
    valid='Find में parent pointers के माध्यम से root तक पहुँचते हैं।'
    fixed='Path compression भविष्य में रास्तों को छोटा करती है।'
    def generate(schema, task, chunks, **options):
        calls.append((task,chunks,options))
        if len(calls)==1:
            return schema(segments=[dict(id='0',text=valid),dict(id='1',text=batch[1]['text'])],chunk_ids=['0','1'])
        return schema(segments=[dict(id='1',text=fixed)],chunk_ids=['1'])
    monkeypatch.setattr(media.gen,'generate',generate)
    result=REAL_TEACHING_SCRIPT(batch,'hi','easy','Find')
    assert [s.text for s in result.segments]==[valid,fixed]
    assert len(calls)==2 and calls[1][1]==[dict(id='1',text=batch[1]['text'])]
    assert 'ORIGINAL source' in calls[1][0]
    assert 'हिन्दी' in calls[0][2]['system_instruction']
    assert calls[1][2]['timeout_seconds'] <= calls[0][2]['timeout_seconds']


def test_wrong_language_correction_is_bounded_and_not_accepted(monkeypatch):
    calls=[]
    def generate(schema, task, chunks, **options):
        calls.append(chunks)
        return schema(segments=[dict(id='0',text='This stays in English.')],chunk_ids=['0'])
    monkeypatch.setattr(media.gen,'generate',generate)
    with pytest.raises(media.NarrationLanguageError):
        REAL_TEACHING_SCRIPT([dict(id='0',text='The civil service supports the government.')],'hi','easy','Civil service')
    assert len(calls)==2


def test_language_ratio_counts_letters_not_combining_marks():
    # Combining marks alone must not make an English explanation pass as Hindi.
    result=media.TeachingScript(segments=[dict(id='0',text='This is still an English explanation. '+'\u093e'*30)],chunk_ids=['0'])
    with pytest.raises(media.NarrationLanguageError):
        media.validate_script(result,[dict(id='0',text='This is an English explanation.')],'hi')


def test_hindi_prepares_one_source_segment_at_a_time(tmp_path, monkeypatch):
    batches=[]
    def script(batch, language, level, title):
        batches.append([s['id'] for s in batch])
        return media.TeachingScript(segments=[dict(id=s['id'],text='इस विषय को ध्यान से समझिए और सीखिए। '+s['text']) for s in batch],chunk_ids=[s['id'] for s in batch])
    monkeypatch.setattr(media,'teaching_script',script)
    monkeypatch.setattr(media.PiperSpeech,'synthesize',lambda self,*args: fake_speech(*args))
    saved=dict(version='native-test',title='Find',status='ready',parts=[dict(heading='Find',explanation='Find follows the root. Path compression shortens paths.',sources=[],supplements=[])])
    with LessonExecutor() as queue:
        service=media.MediaLessons(queue,Lock(),lambda *args:(tmp_path,saved,'parent'),lambda *args:None,RLock())
        service.prepare('doc','find','easy','audio',language='hi')
        state=wait(service,'audio',language='hi')
        assert state['status']=='ready' and batches==[['0'],['1']]


def test_nontechnical_subject_cannot_be_silently_replaced():
    source=dict(id='0',text='The cabinet secretary oversees all civil servants.')
    assert 'cabinet secretary' in media.script_terms(source['text'])
    wrong=media.TeachingScript(segments=[dict(id='0',text='सर्वोच्च अधिकारी सभा के सदस्य सभी नौकरों को जांचते हैं।')],chunk_ids=['0'])
    with pytest.raises(ValueError,match='terminology'):
        media.validate_script(wrong,[source],'hi')


def test_voice_change_reuses_scripts_without_model_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(media, 'teaching_script', REAL_TEACHING_SCRIPT)
    calls=[]
    def generate(schema, task, chunks, **kwargs):
        calls.append([c['id'] for c in chunks])
        return schema(segments=[dict(id=c['id'],text=c['text']) for c in chunks],chunk_ids=[c['id'] for c in chunks])
    monkeypatch.setattr(media.gen,'generate',generate)
    syntheses=[]
    def speak(self,text,language,target):
        syntheses.append(text)
        fake_speech(text,language,target)
    monkeypatch.setattr(media.PiperSpeech,'synthesize',speak)
    with LessonExecutor() as queue:
        service=media.MediaLessons(queue,Lock(),lambda *args:(tmp_path,lesson(),'parent'),lambda *args:None,RLock())
        service.prepare('doc','find','easy','audio')
        before=wait(service,'audio')
        assert before['status']=='ready' and len(calls)==0
        model_calls=len(calls)
        voice=service.speech.identity('en')
        monkeypatch.setattr(service.speech,'identity',lambda language:[voice,'different-voice'])
        service.prepare('doc','find','easy','audio')
        after=wait(service,'audio')
        assert after['status']=='ready' and after['id']!=before['id']
        assert len(calls)==model_calls
        assert len(syntheses)==2*len(before['sentences'])
        assert all(s['script_cache_hit'] for s in after['sentences'])
        assert [s['spoken_text'] for s in before['sentences']]==[s['spoken_text'] for s in after['sentences']]
        # A changed source must not reuse the old scripts.
        saved=lesson();saved['parts'][0]['explanation']='Union merges two sets.'
        service.context=lambda *args:(tmp_path,saved,'parent')
        service.prepare('doc','find','easy','audio')
        assert wait(service,'audio')['status']=='ready'
        assert len(calls)==model_calls==0


def test_shared_script_cache_keys_and_corruption(tmp_path):
    batch=media.transcript(lesson())[:1]
    state=dict(source_version='v1',title='Find')
    directory=tmp_path/'media'/'voice1'
    path,context,source_hash=media.script_cache(directory,'doc','find','easy',False,'en',state,batch)
    other=media.script_cache(tmp_path/'media'/'voice2','doc','find','easy',False,'en',state,batch)[0]
    assert path==other
    for args in [('other','find','easy',False,'en'),('doc','other','easy',False,'en'),
                 ('doc','find','expert',False,'en'),('doc','find','easy',True,'en'),('doc','find','easy',False,'hi')]:
        assert media.script_cache(directory,*args,state,batch)[0]!=path
    assert media.script_cache(directory,'doc','find','easy',False,'en',dict(state,source_version='v2'),batch)[0]!=path
    script=media.TeachingScript(segments=[dict(id=batch[0]['id'],text=batch[0]['text'])],chunk_ids=[batch[0]['id']])
    media.atomic(path,dict(context=context,source_hash=source_hash,script=script.model_dump()))
    assert media.cached_script(path,batch,'en',source_hash,context)==script
    media.atomic(path,dict(context=context,source_hash=source_hash,script={'segments':[]}))
    assert media.cached_script(path,batch,'en',source_hash,context) is None
    path.write_text('broken')
    assert media.cached_script(path,batch,'en',source_hash,context) is None


def test_wav_cache_uses_actual_script_language_and_voice(tmp_path):
    directory=tmp_path/'media'/'artifact'
    one=media.speech_cache(directory,'Find follows the root.','en',['voice-a'])
    assert one==media.speech_cache(tmp_path/'media'/'other','Find follows the root.','en',['voice-a'])
    assert one!=media.speech_cache(directory,'Find follows the parent.','en',['voice-a'])
    assert one!=media.speech_cache(directory,'Find follows the root.','hi',['voice-a'])
    assert one!=media.speech_cache(directory,'Find follows the root.','en',['voice-b'])


def test_corrupt_shared_audio_is_resynthesized_without_regenerating_script(tmp_path, monkeypatch):
    calls=[]
    monkeypatch.setattr(media.PiperSpeech,'synthesize',lambda self,text,language,target:(calls.append(text),fake_speech(text,language,target)))
    with LessonExecutor() as queue:
        service=media.MediaLessons(queue,Lock(),lambda *args:(tmp_path,lesson(),'parent'),lambda *args:None,RLock())
        service.prepare('doc','find','easy','audio')
        state=wait(service,'audio')
        assert state['status']=='ready'
        initial=len(calls)
        sentence=state['sentences'][0]
        directory=tmp_path/'media'/state['id']
        # Unlink the artifact first; cached WAVs may share their inode.
        (directory/(sentence['id']+'.wav')).unlink()
        cached=media.speech_cache(directory,sentence['spoken_text'],'en',service.speech.identity('en'))
        cached.write_bytes(b'corrupt')
        def no_generation(*args,**kwargs):
            pytest.fail('A valid saved script must be reused during audio repair')
        monkeypatch.setattr(media,'teaching_script',no_generation)
        service.prepare('doc','find','easy','audio')
        repaired=wait(service,'audio')
        assert repaired['status']=='ready' and len(calls)==initial+1
        assert media.wav_duration(cached)>0


def test_indictrans_selection_does_not_invalidate_english_or_slides(tmp_path,monkeypatch):
    with LessonExecutor() as queue:
        service=media.MediaLessons(queue,Lock(),lambda *args:(tmp_path,lesson(),'parent'),lambda *args:None,RLock())
        english=service.get('doc','find','easy','audio')['id']
        hindi=service.get('doc','find','easy','audio',language='hi')['id']
        slides=service.get('doc','find','easy','slides')['id']
        monkeypatch.setenv('AUDIO_TRANSLATION_BACKEND','indictrans')
        assert service.get('doc','find','easy','audio')['id']==english
        assert service.get('doc','find','easy','slides')['id']==slides
        assert service.get('doc','find','easy','audio',language='hi')['id']!=hindi


def test_native_offline_route_never_calls_qwen_and_reuses_audio(tmp_path,monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATION_BACKEND','indictrans')
    import audio_translation
    calls=[]
    class Translator:
        def translate(self,text,language,terms):
            calls.append((text,language))
            return 'इस विषय को समझिए और इसे ध्यान से पढ़िए। '+text
    monkeypatch.setattr(audio_translation,'IndicTranslator',Translator)
    monkeypatch.setattr(media,'teaching_script',lambda *args:pytest.fail('Qwen should not be called for offline translation'))
    monkeypatch.setattr(media.PiperSpeech,'synthesize',lambda self,*args:fake_speech(*args))
    with LessonExecutor() as queue:
        service=media.MediaLessons(queue,Lock(),lambda *args:(tmp_path,lesson(),'parent'),lambda *args:None,RLock())
        service.prepare('doc','find','easy','audio',language='hi')
        ready=wait(service,'audio',language='hi')
        assert ready['status']=='ready' and len(calls)==len(ready['sentences'])
        assert service.prepare('doc','find','easy','audio',language='hi')['cached']
        assert len(calls)==len(ready['sentences'])


def test_native_literal_notation_does_not_require_invented_prose():
    for text in ['O(alpha(n))','2 + 2 = 4','CPU']:
        result=media.TeachingScript(segments=[dict(id='0',text=text)],chunk_ids=['0'])
        assert media.validate_script(result,[dict(id='0',text=text)],'hi') is result
