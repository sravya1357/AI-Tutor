import os
import json
import time

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

import main
import generation as gen
import pipeline as rag


def pdf(word):
    with pymupdf.open() as doc:
        for i in (1, 2):
            page = doc.new_page()
            page.insert_text((40,50), f"Chapter {i}", fontsize=18)
            page.insert_text((40,90), f"{word} is a subject. Study part {i}.")
        return doc.tobytes()


class LocalTestEncoder:
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [1., float("atoms" in text)]

    def windows(self, text):
        yield text


def finish(client, data):
    response = client.post("/api/documents", files={"file": ("sample.pdf", data)})
    assert response.status_code == 202
    key = response.json()["id"]
    for _ in range(1200):
        meta = next(m for m in client.get("/api/documents").json() if m["id"] == key)
        if meta["status"] != "processing":
            return meta
        time.sleep(.1)
    pytest.fail("Processing timed out")


def test_lesson_queue_yields_between_sections(tmp_path, monkeypatch):
    from threading import Event
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(rag, "encoder", LocalTestEncoder)
    main.db.cache_clear()
    entered, release = Event(), Event()
    calls = []

    def planned(module, chunks, level, retrieve):
        part = {"topic_index": 0, "heading": "Chapter 1", "chunks": chunks}
        return [part] * (3 if level == "easy" else 1)

    def rendered(part, level, **kwargs):
        calls.append(level)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return {"topic_index": 0, "heading": part["heading"],
                "processed_chunk_ids": [c["id"] for c in part["chunks"]]}

    monkeypatch.setattr(main.learning, "plan", planned)
    monkeypatch.setattr(main.learning, "render_part", rendered)
    with TestClient(main.app) as client:
        doc = finish(client, pdf("lesson queue"))
        path = f"/api/documents/{doc['id']}/modules/m1/lessons/"
        assert client.post(path+"easy").status_code == 202
        try:
            assert entered.wait(5)
            assert client.post(path+"expert").json()["status"] == "queued"
        finally:
            release.set()
        for _ in range(100):
            if client.get(path+"expert").json()["status"] == "ready":
                break
            time.sleep(.01)
        assert client.get(path+"expert").json()["status"] == "ready"
        assert client.get(path+"easy").json()["status"] == "paused"
        assert calls == ["easy", "expert"]
        client.post(path+"easy")
        main.app.state.lessons.submit(lambda: None).result(timeout=3)
        assert client.get(path+"easy").json()["status"] == "ready"
        assert calls == ["easy", "expert", "easy", "easy"]


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    def offline(*args, **kwargs):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx, "post", offline)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    main.db.cache_clear()
    if not os.getenv("REAL_MODEL"):
        monkeypatch.setattr(rag, "encoder", LocalTestEncoder)
    with TestClient(main.app) as client:
        assert client.get("/docs").is_success
        assert client.post("/api/documents", files={"file": ("bad.pdf", b"bad")}).status_code == 400
        assert finish(client, b"%PDF-broken")["status"] == "failed"
        original_pdf = pdf("atoms")
        a = finish(client, original_pdf)
        duplicate = client.post("/api/documents",files={"file":("same-again.pdf",original_pdf)})
        assert duplicate.json()["id"] == a["id"] and duplicate.json()["duplicate"]
        b = finish(client, pdf("trees"))
        assert a["status"] == b["status"] == "ready"
        path = "/api/documents/" + a["id"]
        query = {"question":"atoms"}
        cache = tmp_path / a["id"] / "keywords.json"
        assert "atoms" in main.read(cache)["postings"]
        main.indices.clear()
        with monkeypatch.context() as patch:
            def unexpected(*args):
                pytest.fail("Keyword mode should only load the persisted postings")
            patch.setattr(rag, "encoder", unexpected)
            patch.setattr(rag, "keyword_index", unexpected)
            data = client.post(path+"/search", json=dict(query, mode="keyword")).json()
            assert list(data) == ["keyword"] and data["keyword"][0]["module_id"]
        assert client.post(path+"/search", json=dict(query, mode="bogus")).status_code == 422
        filtered = client.post(path+"/search",json=dict(query,page=1)).json()
        assert all(c["page"] == 1 for hits in filtered.values() for c in hits)
        results = client.post(path+"/search", json=query).json()
        assert set(results) == {"semantic","hybrid","keyword"}
        for hits in results.values():
            assert {c["page"] for c in hits} == {1,2}
            assert all("trees" not in c["text"] for c in hits)
        fallback = client.post(path+"/chat", json=query).json()
        assert fallback["fallback"] and fallback["sources"]
        assert client.post(path+"/knowledge/0/0").status_code == 503
        assert not client.get(path+"/knowledge").json()["modules"][0]["topics"][0]["generated"]

        def fake_ollama(url, **kwargs):
            body = kwargs["json"]
            assert url == "http://127.0.0.1:11434/api/chat"
            assert kwargs["trust_env"] is False and "headers" not in kwargs
            assert body["model"] == "qwen3:8b"
            assert body["think"] is body["stream"] is body["truncate"] is False
            prompt = body["messages"][1]["content"]
            sources = json.loads(prompt.split("\nExcerpts: ")[1])
            ids = [next(iter(sources))]
            schema = body["format"]
            assert schema["properties"]["chunk_ids"]["items"].pop("enum") == list(sources)
            assert schema in (gen.Answer.model_json_schema(), gen.Draft.model_json_schema())
            if "answer" in schema["properties"]:
                reply = dict(answer="atoms", chunk_ids=ids)
            else:
                reply = dict(title="Topic", definition="A subject", explanation="Study it",
                             subtopics=[], examples=[], key_concepts=[], chunk_ids=ids)
            return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

        monkeypatch.setattr(httpx, "post", fake_ollama)
        assert client.post(path+"/knowledge/0/0").json()["generated"]
        assert client.post(path+"/knowledge/1/0").json()["generated"]
        monkeypatch.setattr(httpx, "post", offline)
        assert client.post(path+"/knowledge/0/0").json()["generated"]
        monkeypatch.setattr(httpx, "post", fake_ollama)
        main.app.state.pool.submit(lambda:None).result(timeout=10)
        notes = client.get(path+"/knowledge?download=true").json()
        assert [m["topics"][0]["pages"] for m in notes["modules"]] == [[1],[2]]
        assert client.post(path+"/chat", json=query).json()["sources"][0]["id"]
        preview = client.get(path+"/pages/1/image")
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert preview.content.startswith(bytes([137, 80, 78, 71]))
        assert client.get(path+"/pages/0/image").status_code == 404
        assert client.get(path+"/pages/3/image").status_code == 404
        assert client.get(path+"/evaluation").json()["available"] is False
        assert client.get(path+"/evaluation/export?format=csv").status_code == 200
        modules = client.get(path+"/modules").json()
        preview = client.get(path+"/modules/"+modules[0]["id"]+"/preview").json()
        assert preview["previews"][0]["easy"]["page"] == 1
        assert "atoms" in preview["previews"][0]["intermediate"]["text"]
        assert preview["previews"][0]["expert"][0]["page"] == 1
        lesson_root = path + "/modules/" + modules[0]["id"] + "/lessons/"
        assert client.get(lesson_root+"easy").json()["status"] == "idle"
        assert client.get(lesson_root+"invalid").status_code == 422
        lesson_calls = []

        def lesson_ollama(url, **kwargs):
            body = kwargs["json"]
            raw, prompt = body["messages"][1]["content"].removeprefix("Excerpts: ").split("\nTask: ", 1)
            sources = json.loads(raw)
            assert all("atoms" in value and "trees" not in value for value in sources.values())
            assert list(sources) == body["format"]["properties"]["chunk_ids"]["items"]["enum"]
            level = next(level for level in ("easy", "intermediate", "expert")
                         if f"Write a {level} lesson" in prompt)
            lesson_calls.append(level)
            field = main.learning.FORMATS[level][1]
            assert field in body["format"]["required"]
            result = dict(explanation=f"{level.title()} lesson from the PDF.",
                          chunk_ids=list(sources),
                          supplements=[dict(kind="analogy", text="Picture a tiny building block.")]
                          if level == "easy" else [])
            result[field] = f"{level.title()} teaching detail."
            return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

        monkeypatch.setattr(httpx, "post", lesson_ollama)
        from contextlib import contextmanager
        @contextmanager
        def lesson_stream(method, url, **kwargs):
            response = httpx.post(url, **kwargs)
            data = response.json()
            data.update(done=True, done_reason="stop")
            yield type("Stream", (), {"status_code": 200, "is_success": True,
                                       "iter_lines": lambda _: iter([json.dumps(data)])})()
        monkeypatch.setattr(httpx, "stream", lesson_stream)
        for level in ("easy", "intermediate", "expert"):
            assert client.post(lesson_root+level).status_code == 202
            main.app.state.lessons.submit(lambda: None).result(timeout=10)
            result = client.get(lesson_root+level).json()
            assert result["status"] == "ready", result.get("error")
            assert result["topics"] == [notes["modules"][0]["topics"][0]["title"]]
            assert result["parts"][0]["sources"][0]["page"] == 1
            assert result["parts"][0]["explanation"].startswith(level.title())
            assert result["parts"][0]["focus_label"] == main.learning.FORMATS[level][2]
            assert client.post(lesson_root+level).json()["status"] == "ready"
        assert lesson_calls == ["easy", "intermediate", "expert"]
        # An unknown citation never appears in a published lesson.
        monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
        def invalid_citation(*args, **kwargs):
            result = dict(explanation="Unsupported answer.", key_idea="Invalid example.",
                          chunk_ids=["outside"], supplements=[])
            return httpx.Response(200, json={"message": {"content": json.dumps(result)}})
        monkeypatch.setattr(httpx, "post", invalid_citation)
        assert client.get(lesson_root+"easy").json()["status"] == "idle"
        client.post(lesson_root+"easy")
        main.app.state.lessons.submit(lambda: None).result(timeout=10)
        result = client.get(lesson_root+"easy").json()
        assert result["status"] == "failed" and result["parts"] == []
        assert "unknown source" in result["error"]
        stream_calls = []
        def streamed(question, evidence, history):
            stream_calls.append(question)
            yield dict(type="answer", answer="An incremental answer.")
            yield dict(type="done", answer="A final answer.", sources=evidence[:1])
        monkeypatch.setattr(gen, "stream_answer", streamed)
        body = dict(question="A distinct streaming question")
        response = client.post(path+"/chat/stream", json=body)
        events = [json.loads(line) for line in response.text.splitlines()]
        assert [e["type"] for e in events] == ["sources", "answer", "done"]
        assert events[0]["sources"] and events[-1]["sources"]
        again = client.post(path+"/chat/stream", json=body)
        cached = [json.loads(line) for line in again.text.splitlines()]
        assert cached[-1]["cached"] and len(stream_calls) == 1
        def broken(*args):
            raise gen.GenerationError("Interrupted stream.")
            yield
        monkeypatch.setattr(gen, "stream_answer", broken)
        failed = client.post(path+"/chat/stream", json=dict(question="Another unique question"))
        assert json.loads(failed.text.splitlines()[-1])["fallback"]
        assert main.inference.acquire(blocking=False)
        main.inference.release()
        migrated = main.reindex_document(main.UUID(a["id"]))
        assert migrated["collection"] != a["id"]
        assert (tmp_path/a["id"]/"backups").exists()
        assert client.post(path+"/search",json=dict(query,page=1)).json()["hybrid"][0]["page"] == 1
        assert client.delete(path).is_success
        assert not cache.exists()
        history = client.get("/api/documents/history").json()
        assert any(row["id"] == a["id"] for row in history)
        archived = client.get("/api/documents/history/"+a["id"]+"/pdf")
        assert archived.status_code == 200
        assert archived.headers["content-type"].startswith("application/pdf")
        assert archived.content == original_pdf
        assert (tmp_path/"history"/a["id"]/"source.pdf").exists()
        assert client.post(path+"/search", json=query).status_code == 404
        assert client.post("/api/documents/"+b["id"]+"/search",json=query).json()["keyword"] == []
    with TestClient(main.app) as restarted:
        assert any(row["id"] == a["id"] for row in restarted.get("/api/documents/history").json())
        assert restarted.get("/api/documents/history/"+a["id"]+"/pdf").content == original_pdf
        assert all(row["id"] != a["id"] for row in restarted.get("/api/documents").json())


@pytest.mark.parametrize("pages,limit", [(1,3),(5,3),(6,5),(10,5),(11,8),(20,8),
                                          (21,12),(50,12),(51,20),(100,20),(101,30)])
def test_limits_keep_all_chunks(pages, limit):
    assert rag.module_limit(pages) == limit
    sections = [(f"Chapter {n}", 1, {1:["Source passage " + str(n)]}) for n in range(1, 36)]
    chunks = rag.split(sections, LocalTestEncoder(), pages)
    notes = main.source_notes(dict(name="course.pdf", id="demo"), chunks)
    assert len(notes.modules) == limit
    assert len(chunks) == 35
    assert [cid for m in notes.modules for t in m.topics for cid in t.chunk_ids] == [c["id"] for c in chunks]
    assert all(c["module_id"] == m.module_id for m in notes.modules for t in m.topics
               for c in chunks if c["id"] in t.chunk_ids)


def test_hierarchy_and_neighbors():
    sections = [
        ("Chapter 1 Networks", 1, {1:["TCP/IP networking"]}),
        ("Definition", 4, {1:["IP routes data."]}),
        ("Example", 4, {2:["A router forwards a packet."]}),
        ("Chapter 2 Security", 1, {3:["A SHA-256 digest."]}),
    ]
    chunks = rag.split(sections, LocalTestEncoder(), 3)
    notes = main.source_notes(dict(name="course.pdf", id="demo"), chunks)
    assert len(notes.modules) == 2
    assert [s.title for s in notes.modules[0].topics[0].subtopics] == ["Definition","Example"]
    assert [(c["id"],c["page"]) for c in rag.context(chunks,[chunks[2]])] == [("c3",2),("c2",1)]


def test_technical_postings_and_duplicate_removal():
    assert rag.tokens("TCP/IP, SHA‑256, C++") == ["tcp/ip", "sha-256", "c++"]
    texts = ["C++ templates", "C++ templates", "SHA-256 digest", "TCP/IP layers", "C compiler"]
    chunks = [dict(id=f"c{i}", heading="Overview", module_title="Systems", text=t)
              for i,t in enumerate(texts)]
    index = rag.keyword_index(chunks)
    for q, expected in [("C++","c0"), ("sha-256","c2"), ("TCP/IP","c3")]:
        result = rag.rankings(None, chunks, index, q, None, 5, "keyword")
        assert [r["id"] for r in result["keyword"]] == [expected]
    assert rag.bm25(index, chunks, "systems")


def test_continuations_and_overlapping_titles():
    sections = [
        ("Computer Networks", 2, {1:["Packet switching"]}),
        ("Computer Networks Cont…", 2, {2:["Network layers"]}),
        ("Computer Networks Example 1", 2, {3:["A routed packet"]}),
        ("Chapter 2 Security", 1, {4:["Hash functions"]}),
    ]
    chunks = rag.split(sections, LocalTestEncoder(), 4)
    assert [r["module_id"] for r in chunks] == ["m1","m1","m1","m2"]
    assert [r["page"] for r in chunks] == [1,2,3,4]
    assert len(rag.context(chunks, [chunks[2]])) == 2


def test_semantic_only_and_rrf():
    class Collection:
        def query(self, **kw):
            return {"ids":[["b","a","c"]], "distances":[[.1,.2,.3]]}
    chunks = [dict(id=t, heading="Course", module_title="Overview", text=text)
              for t,text in zip("abc", ["C++", "Pointers", "Pointer types"])]
    model = LocalTestEncoder()
    semantic = rag.rankings(Collection(),chunks,None,"C++",model,2,"semantic")
    assert list(semantic) == ["semantic"] and semantic["semantic"][0]["id"] == "b"
    fused = rag.rankings(Collection(),chunks,rag.keyword_index(chunks),"C++",model,2,"hybrid")
    assert fused["hybrid"][0]["id"] == "a"
    assert fused["hybrid"][0]["score"] == pytest.approx(1/61 + 1/62, abs=1e-6)


@pytest.mark.parametrize("status, data, expected", [
    (400, {"error":"input length exceeds context window"}, "exceeds context"),
    (404, {}, "ollama pull qwen3:4b"),
    (500, {"error":"insufficient memory"}, "memory"),
    (200, {"done_reason":"length"}, "generation limit"),
    (200, {"message":{"content":"{}"}}, "invalid structured"),
    (200, {"message":{"content":'{"answer":"invented","chunk_ids":["fake"]}'}}, "unknown source"),
])
def test_ollama_errors(monkeypatch, status, data, expected):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    def respond(url, **kwargs):
        assert kwargs["json"]["model"] == "qwen3:4b"
        return httpx.Response(status, json=data)
    monkeypatch.setattr(httpx, "post", respond)
    with pytest.raises(gen.GenerationError, match=expected):
        gen.answer("why", [{"id":"c1", "text":"Real"}])


def test_timeout(monkeypatch):
    def slow(*args, **kwargs):
        raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(httpx, "post", slow)
    with pytest.raises(gen.GenerationError) as err:
        gen.answer("why", [])
    assert err.value.status == 504


@pytest.mark.skipif(not os.getenv("LIVE_OLLAMA"), reason="Set LIVE_OLLAMA=1 for local inference")
def test_live_ollama():
    chunks = [dict(id="c1", page=7, text="A triangle is a polygon with three sides.")]
    topic = gen.topic(chunks)
    assert topic.pages == [7] and topic.chunk_ids == ["c1"]
    result = gen.answer("How many sides does a triangle have?", chunks)
    assert result["sources"] == chunks
    assert "three" in result["answer"].lower() or "3" in result["answer"]


@pytest.mark.skipif(not os.getenv("REAL_MODEL"), reason="Set REAL_MODEL=1 to use MiniLM")
def test_token_limit():
    encoder = rag.encoder()
    parts = list(encoder.windows("thermodynamics " * 1000))
    assert len(parts)>1
    assert all(len(encoder.tokenizer.encode(p).ids) <= encoder.max_seq_length for p in parts)
    vectors = encoder.embed_documents(["cat", "kitten", "aerodynamic turbine"])
    assert len(vectors[0]) == 384
    assert rag.np.dot(vectors[0], vectors[1]) > rag.np.dot(vectors[0], vectors[2])
    paragraph = ("SHA-256 produces a digest. TCP/IP connects networks.\n" * 38).strip()
    chunks = rag.split([("Network protocols", 2, {8:[paragraph]})], encoder, 8)
    assert len(chunks) > 1
    assert " ".join(" ".join(c["text"] for c in chunks).split()) == " ".join(paragraph.split())
    for c in chunks:
        assert c["page"] == 8
        assert len(encoder.tokenizer.encode(rag.embedding_text(c, encoder)).ids) <= 256




def test_tutor_context_follows_sources_and_covers_document():
    chunks = [dict(id=f"c{i}", text=f"Distinct passage {i}", page=i+1,
                   module_id="m", section=str(i)) for i in range(30)]
    evidence = rag.tutor_context(chunks, [chunks[0]], ["c27", "missing"])
    assert "c27" in {c["id"] for c in evidence}
    assert len({c["id"] for c in evidence}) == len(evidence)
    overview = rag.tutor_context(chunks, [chunks[0]], overview=True)
    assert overview[0]["id"] == "c0" and overview[-1]["id"] == "c29"
    assert len(overview) == 10



def test_tutor_retries_planning_in_answer(monkeypatch):
    replies = iter(["The student asked about sorting. I need to find relevant excerpts.",
                    "Sorting arranges items in a defined order."])
    calls = []
    def generate(schema, task, chunks):
        calls.append(task)
        return gen.Answer(answer=next(replies), chunk_ids=["c1"])
    monkeypatch.setattr(gen, "generate", generate)
    result = gen.answer("Explain sorting", [dict(id="c1", text="Sorting arranges items.")])
    assert result["answer"] == "Sorting arranges items in a defined order."
    assert len(calls) == 2


def test_tutor_discards_think_tags(monkeypatch):
    monkeypatch.setattr(gen, "generate", lambda *args: gen.Answer(
        answer="<think>Private planning</think>Sorting orders items.", chunk_ids=["c1"]))
    assert gen.answer("Sorting?", [dict(id="c1", text="Sorting orders items.")])["answer"] == "Sorting orders items."


def test_tutor_never_returns_persistent_planning(monkeypatch):
    monkeypatch.setattr(gen, "generate", lambda *args: gen.Answer(
        answer="Let me analyze the excerpts.", chunk_ids=["c1"]))
    with pytest.raises(gen.GenerationError, match="direct answer"):
        gen.answer("Sorting?", [dict(id="c1", text="Sorting orders items.")])



def test_incremental_json_answer():
    assert gen.partial_answer('{"answer":"Line one\\nLine two') == "Line one\nLine two"
    assert gen.partial_answer('{"answer":"An escaped \\"quote\\"') == 'An escaped "quote"'
    assert gen.partial_answer('{"answer":"Incomplete \\u20') == "Incomplete "
    assert gen.partial_answer('{"chunk_ids":["c1"]') == ""


def test_ollama_streaming_validation(monkeypatch):
    from contextlib import contextmanager
    text = "Sorting arranges values into a specified order, such as ascending numerical order."
    raw = json.dumps(dict(answer=text, chunk_ids=["c1"]))
    @contextmanager
    def streaming(*args, **kwargs):
        assert kwargs["json"]["stream"] is True
        assert kwargs["json"]["options"]["num_predict"] == 384
        lines = [json.dumps(dict(message=dict(content=raw[:90], thinking="Do not display this"))),
                 json.dumps(dict(message=dict(content=raw[90:]), done=True))]
        yield httpx.Response(200, content="\n".join(lines).encode())
    monkeypatch.setattr(httpx, "stream", streaming)
    events = list(gen.stream_answer("Explain sorting", [dict(id="c1", text=text)]))
    assert events[0]["type"] == "answer"
    assert events[-1] == dict(type="done", answer=text, sources=[dict(id="c1", text=text)])
    assert all("Do not display" not in e["answer"] for e in events)


def test_mode_prefetch_is_ignored_and_selected_mode_generates_on_demand(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(rag, "encoder", LocalTestEncoder)
    main.db.cache_clear()
    calls = []
    def planned(module, chunks, level, retrieve):
        return [{"topic_index": 0, "heading": "Chapter 1", "chunks": chunks}] * 3
    def rendered(part, level, **kwargs):
        calls.append(level)
        return {"topic_index": 0, "heading": part["heading"],
                "processed_chunk_ids": [c["id"] for c in part["chunks"]]}
    monkeypatch.setattr(main.learning, "plan", planned)
    monkeypatch.setattr(main.learning, "render_part", rendered)
    with TestClient(main.app) as client:
        doc = finish(client, pdf("prefetch"))
        path = f"/api/documents/{doc['id']}/modules/m1/lessons/expert"
        client.post(path + "?prefetch=true")
        main.app.state.lessons.submit(lambda: None).result(timeout=5)
        assert client.get(path).json()["status"] == "idle"
        assert calls == []
        client.post(path)
        main.app.state.lessons.submit(lambda: None).result(timeout=5)
        assert client.get(path).json()["status"] == "ready"
        assert calls == ["expert"] * 3


def test_selected_mode_moves_ahead_of_queued_background_work():
    from threading import Event
    from lesson_queue import LessonExecutor
    entered, release = Event(), Event()
    calls = []
    def block():
        entered.set()
        assert release.wait(3)
    with LessonExecutor() as queue:
        queue.submit_key("old", 1, block)
        assert entered.wait(1)
        try:
            queue.submit_key("old", 1, calls.append, "old")
            queue.submit_key("selected", 2, calls.append, "selected")
            queue.prioritize("selected")
        finally:
            release.set()
        queue.submit(lambda: None).result(timeout=3)
    assert calls == ["selected", "old"]


def test_restore_history_preserves_saved_learning_and_rebuilds_search(tmp_path, monkeypatch):
    from uuid import uuid4
    monkeypatch.setattr(main, 'ROOT', tmp_path)
    monkeypatch.setattr(rag, 'encoder', LocalTestEncoder)
    main.db.cache_clear()
    with TestClient(main.app) as client:
        document=finish(client,pdf('Union Find'))
        doc=document['id']; path=tmp_path/doc
        original=(path/'source.pdf').read_bytes()
        knowledge=json.loads((path/'knowledge.json').read_text())
        (path/'media'/'saved').mkdir(parents=True)
        (path/'media'/'saved'/'lesson.wav').write_bytes(b'saved audio')
        (path/'lessons').mkdir(exist_ok=True)
        (path/'lessons'/'saved.json').write_text('{"saved":true}')
        migrated = main.reindex_document(main.UUID(doc))
        assert migrated['collection'] != doc
        assert client.delete('/api/documents/'+doc).is_success
        assert not path.exists()
        restore='/api/documents/history/'+doc+'/restore'
        response=client.post(restore)
        assert response.status_code == 202 and response.json()['restored']
        assert client.post(restore).status_code == 202  # duplicate click is safe
        for _ in range(200):
            restored=next(d for d in client.get('/api/documents').json() if d['id']==doc)
            if restored['status'] != 'processing': break
            time.sleep(.01)
        assert restored['status']=='ready'
        assert (path/'source.pdf').read_bytes()==original
        assert (path/'media'/'saved'/'lesson.wav').read_bytes()==b'saved audio'
        assert json.loads((path/'lessons'/'saved.json').read_text())=={'saved':True}
        assert json.loads((path/'knowledge.json').read_text())==knowledge
        assert client.get('/api/documents/history').json()==[]
        search=client.post('/api/documents/'+doc+'/search',json={'question':'Union Find','mode':'hybrid'})
        assert search.status_code==200 and search.json()['hybrid']
        assert client.post('/api/documents/history/'+str(uuid4())+'/restore').status_code==404
    with TestClient(main.app) as client:
        assert any(d['id']==doc for d in client.get('/api/documents').json())
        assert client.get('/api/documents/history').json()==[]
        assert client.delete('/api/documents/'+doc).is_success
        assert any(d['id']==doc for d in client.get('/api/documents/history').json())


def test_restore_rejects_reuploaded_duplicate_without_losing_history(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'ROOT', tmp_path)
    monkeypatch.setattr(rag, 'encoder', LocalTestEncoder)
    main.db.cache_clear()
    with TestClient(main.app) as client:
        data=pdf('Restore duplicate')
        archived=finish(client,data)
        assert client.delete('/api/documents/'+archived['id']).is_success
        active=finish(client,data)
        assert active['id']!=archived['id']
        response=client.post('/api/documents/history/'+archived['id']+'/restore')
        assert response.status_code==409
        assert (tmp_path/'history'/archived['id']/'source.pdf').read_bytes()==data
        assert (tmp_path/active['id']/'source.pdf').read_bytes()==data


def test_permanently_remove_archived_pdf_and_all_saved_files(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'ROOT', tmp_path)
    monkeypatch.setattr(rag, 'encoder', LocalTestEncoder)
    main.db.cache_clear()
    with TestClient(main.app) as client:
        removed=finish(client,pdf('Permanently removed'))
        kept=finish(client,pdf('Keep active'))
        doc=removed['id']; endpoint='/api/documents/history/'+doc
        # An active document cannot be deleted through the History endpoint.
        assert client.delete(endpoint).status_code==404
        saved=tmp_path/doc/'media'/'saved'
        saved.mkdir(parents=True)
        (saved/'lesson.wav').write_bytes(b'saved audio')
        assert client.delete('/api/documents/'+doc).is_success
        archive=tmp_path/'history'/doc
        assert (archive/'media'/'saved'/'lesson.wav').is_file()
        response=client.delete(endpoint)
        assert response.status_code==200 and response.json()['permanent'] is True
        assert not archive.exists()
        assert client.get('/api/documents/history').json()==[]
        assert client.get(endpoint+'/pdf').status_code==404
        assert client.post(endpoint+'/restore').status_code==404
        assert client.delete(endpoint).status_code==404
        assert (tmp_path/kept['id']/'source.pdf').is_file()
        assert client.delete('/api/documents/history/not-a-uuid').status_code==422
    with TestClient(main.app) as client:
        assert client.get('/api/documents/history').json()==[]
        assert (tmp_path/kept['id']/'source.pdf').is_file()
