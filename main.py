import json
import logging
import os
import re
import shutil
import hashlib
from collections import OrderedDict
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from threading import Lock, RLock
from uuid import UUID, uuid4
from typing import Literal

import chromadb
import pymupdf
from chromadb.config import Settings
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict

import generation as gen
import pipeline as rag
import learning

load_dotenv()
ROOT = Path("data")
lock = RLock()
inference = Lock()
busy = set()
indices = {}
answer_cache = OrderedDict()
lesson_jobs = set()
LearningLevel = Literal["easy", "intermediate", "expert"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(maxsize=16)
def cached_chunks(path_string, stamp, size):
    return read(Path(path_string))


def load_chunks(path):
    file = path / "chunks.json"
    stat = file.stat()
    return cached_chunks(str(file),stat.st_mtime_ns,stat.st_size)


def save(path, obj):
    with lock:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
        temp.replace(path)


@lru_cache
def db():
    return chromadb.PersistentClient(path=str(ROOT / "vectors"),
                                     settings=Settings(anonymized_telemetry=False))


@asynccontextmanager
async def lifespan(app):
    ROOT.mkdir(exist_ok=True)
    for path in ROOT.glob("*/meta.json"):
        meta = read(path)
        if meta["status"] == "processing":
            save(path, dict(meta, status="partial" if meta["chunks"] else "failed",
                            error="Processing was interrupted. Retry or re-upload."))
    with ThreadPoolExecutor(max_workers=1) as pool, ThreadPoolExecutor(max_workers=1) as lessons:
        app.state.pool = pool
        app.state.lessons = lessons
        yield


app = FastAPI(title="AI Tutor – Structured Knowledge Engine", lifespan=lifespan)


def folder(doc: UUID):
    path = ROOT / str(doc)
    if not (path / "meta.json").exists():
        raise HTTPException(404, "Document not found")
    return path


def source_notes(meta, chunks):
    """Build usable, cited excerpts without waiting for inference."""
    notes = gen.Knowledge(subject=Path(meta["name"]).stem, document_id=meta["id"], modules=[])
    grouped = {}
    for c in chunks:
        grouped.setdefault(c["module_id"], []).append(c)
    for key, rows in grouped.items():
        title = rows[0]["module_title"]
        module = gen.Module(module_id=key, title=title, topics=[])
        # Repeated slides and subordinate examples share a parent topic.
        parent = title
        batches = []
        for c in rows:
            heading = rag.heading_key(c["heading"])
            current = rag.heading_key(parent)
            if c["level"] <= 2 and heading != current and not heading.startswith(current + " "):
                parent = c["heading"]
            if (not batches or batches[-1][0] != parent or len(batches[-1][1]) >= 6
                    or c["page"] > batches[-1][1][-1]["page"] + 1):
                batches.append((parent, []))
            batches[-1][1].append(c)
        # Avoid a one-chunk tail in a long continuous topic.
        for (prior, previous), (name, tail) in zip(batches, batches[1:]):
            if (len(tail) == 1 and len(previous) == 6 and
                    previous[-1]["page"] + 1 >= tail[0]["page"] and
                    prior == name):
                tail.insert(0, previous.pop())
        for parent, batch in batches:
            subtopics = []
            body = []
            for heading, group in groupby(batch, key=lambda c: c["heading"]):
                passage = "\n\n".join(c["text"] for c in group)
                if heading == parent:
                    body.append(passage)
                else:
                    subtopics.append(gen.Subtopic(title=heading, explanation=passage))
            ids = [c["id"] for c in batch]
            module.topics.append(gen.Topic(
                title=parent, generated=False, definition="",
                explanation="\n\n".join(body) or parent,
                key_concepts=[], subtopics=subtopics, examples=[],
                pages=sorted({c["page"] for c in batch}), source_chunk_ids=ids, chunk_ids=ids))
        notes.modules.append(module)
    return notes


def process(path, meta):
    def update(**changes):
        meta.update(changes)
        save(path / "meta.json", meta)

    try:
        if not meta["chunks"]:
            update(stage="Extracting text", progress=5)
            try:
                pages, sections = rag.extract(path / "source.pdf")
            except (RuntimeError, ValueError, pymupdf.FileDataError) as exc:
                raise gen.GenerationError("Invalid, locked or unreadable PDF. Use a text-based PDF.") from exc
            save(path / "original.json", pages)
            update(stage="Loading MiniLM and splitting sections", progress=15, pages=len(pages))
            model = rag.encoder()
            chunks = rag.split(sections, model, len(pages))
            if not chunks:
                raise gen.GenerationError("No indexable text.")
            save(path / "chunks.json", chunks)
            collection = db().create_collection(path.name, metadata={"hnsw:space": "cosine"},
                                                embedding_function=None)
            for i in range(0, len(chunks), 64):
                update(stage="Indexing passages", progress=30 + int(60*i/len(chunks)))
                batch = chunks[i:i+64]
                texts = [c["text"] for c in batch]
                collection.add(ids=[c["id"] for c in batch], documents=texts,
                               embeddings=model.embed_documents([rag.embedding_text(c, model) for c in batch]),
                               metadatas=[{k:c[k] for k in ("page","section","heading","module_id","module_title","level")} for c in batch])
            indices[path.name] = rag.keyword_index(chunks)
            save(path / "keywords.json", indices[path.name])
            update(chunks=len(chunks), progress=90)
        else:
            chunks = read(path / "chunks.json")

        update(stage="Organizing source notes", progress=95)
        knowledge = source_notes(meta, chunks)
        save(path / "knowledge.json", knowledge.model_dump())
        update(status="ready", stage="Ready", progress=100, modules=len(knowledge.modules),
               topics=sum(len(m.topics) for m in knowledge.modules))
    except Exception as exc:
        if not isinstance(exc, gen.GenerationError):
            logging.exception("Document processing failed")
        update(status="partial" if meta["chunks"] else "failed",
               error=str(exc) if isinstance(exc, gen.GenerationError) else
               "Processing failed. Check the server log and MiniLM download.")
    finally:
        with lock:
            busy.discard(path.name)


def enqueue(path, meta):
    busy.add(path.name)
    meta.update(status="processing", stage="Queued", error="")
    save(path / "meta.json", meta)
    app.state.pool.submit(process, path, meta.copy())
    return meta


@app.get("/api/documents")
def documents():
    with lock:
        return sorted([read(p) for p in ROOT.glob("*/meta.json")], key=lambda d:d["created"], reverse=True)


@app.post("/api/documents", status_code=202)
def upload(file: UploadFile):
    import time
    data = file.file.read(25*1024*1024+1)
    if len(data) > 25*1024*1024:
        raise HTTPException(413, "Maximum file size is 25 MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Select a valid PDF.")
    digest = hashlib.sha256(data).hexdigest()
    path = ROOT / str(uuid4())
    with lock:
        for existing in ROOT.glob("*/meta.json"):
            prior = read(existing)
            prior_source = existing.parent / "source.pdf"
            prior_hash = prior.get("sha256")
            if not prior_hash and prior_source.exists():
                prior_hash = hashlib.sha256(prior_source.read_bytes()).hexdigest()
            if prior_hash == digest:
                return dict(prior, duplicate=True)
        path.mkdir()
        (path / "source.pdf").write_bytes(data)
        return enqueue(path, dict(id=path.name, created=time.time(), name=Path(file.filename or "document.pdf").name,
                                  sha256=digest, progress=0, pages=0, modules=0, topics=0, chunks=0))


@app.post("/api/documents/{doc}/retry", status_code=202)
def retry(doc: UUID):
    with lock:
        path = folder(doc)
        meta = read(path / "meta.json")
        if path.name in busy or meta["status"] != "partial":
            raise HTTPException(409, "Only incomplete module generation can be retried.")
        return enqueue(path, meta)


@app.delete("/api/documents/{doc}")
def delete(doc: UUID):
    with lock:
        path = folder(doc)
        if path.name in busy:
            raise HTTPException(409, "Wait until processing ends.")
        collections = [c.name if hasattr(c,"name") else c for c in db().list_collections()]
        for name in collections:
            if name == path.name or name.startswith(path.name+"-r"):
                db().delete_collection(name)
        indices.pop(path.name, None)
        shutil.rmtree(path)
        return {"deleted": str(doc)}


@app.get("/api/documents/{doc}/knowledge", response_model=gen.Knowledge)
def knowledge(doc: UUID, download: bool=False):
    with lock:
        path = folder(doc) / "knowledge.json"
        if not path.exists():
            raise HTTPException(409, "Knowledge is not ready.")
        if download:
            return FileResponse(path, filename=f"{doc}.json")
        return read(path)


@app.get("/api/documents/{doc}/modules")
def module_list(doc: UUID):
    with lock:
        path = folder(doc) / "knowledge.json"
        if not path.exists():
            return []
        return [{"id": m["module_id"], "title": m["title"], "topic_count": len(m["topics"])}
                for m in read(path)["modules"]]


def lesson_snapshot(doc, module_id, level):
    path = folder(doc)
    notes = path / "knowledge.json"
    if not notes.exists():
        raise HTTPException(409, "The document's modules are still being prepared.")
    module = next((m for m in read(notes)["modules"] if m["module_id"] == module_id), None)
    if module is None:
        raise HTTPException(404, "Module not found.")
    stat = (path / "chunks.json").stat()
    structure = [(t["title"], t.get("source_chunk_ids") or t["chunk_ids"]) for t in module["topics"]]
    version = hashlib.sha256(json.dumps([
        str(doc), module_id, stat.st_mtime_ns, stat.st_size, structure, learning.REVISION,
        os.getenv("OLLAMA_MODEL"), os.getenv("OLLAMA_NUM_CTX"),
    ]).encode()).hexdigest()
    file = path / "lessons" / f"{hashlib.sha256(module_id.encode()).hexdigest()}-{level}.json"
    return path, module, version, file


def lesson_state(module, level, version, file):
    stored = read(file) if file.exists() else {}
    if stored.get("version") == version:
        return stored
    return dict(version=version, level=level, status="idle", parts=[], total=0,
                module_id=module["module_id"], title=module["title"],
                topics=[t["title"] for t in module["topics"]])


@app.get("/api/documents/{doc}/modules/{module_id}/preview")
def module_preview(doc: UUID, module_id: str):
    with lock:
        path, module, _, _ = lesson_snapshot(doc, module_id, "easy")
        chunks = [c for c in load_chunks(path) if c["module_id"] == module_id]
        return {
            "title": module["title"],
            "topics": [t["title"] for t in module["topics"]],
            "previews": learning.source_previews(module, chunks),
        }


def create_lesson(doc, module_id, level, version, file, module, state, plan=None, started=None):
    job = (file, version)
    started = perf_counter() if started is None else started
    continuation = False

    def publish():
        with lock:
            try:
                latest = lesson_snapshot(doc, module_id, level)[2]
            except HTTPException:
                return False
            if latest != version:
                return False
            save(file, state)
            return True

    try:
        if plan is None:
            with lock:
                path, _, latest, _ = lesson_snapshot(doc, module_id, level)
                if latest != version:
                    return
                chunks = [c for c in load_chunks(path) if c["module_id"] == module_id]

            def retrieve(question):
                return search(doc, Query(question=question, mode="hybrid", k=10, module_id=module_id))["hybrid"]

            plan = learning.plan(module, chunks, level, retrieve)
            if not plan:
                raise gen.GenerationError("No PDF passages are available for this module.", 422)
            # Reuse cached sections only when they still match the prefix of this plan.
            matched = []
            for saved, planned in zip(state["parts"], plan):
                if (saved["topic_index"], saved["heading"], saved["processed_chunk_ids"]) != (
                        planned["topic_index"], planned["heading"], [c["id"] for c in planned["chunks"]]):
                    break
                matched.append(saved)
            state.update(parts=matched, total=len(plan))
        index = len(state["parts"])
        if index < len(plan):
            state.update(status="generating")
            with inference:
                if not publish():
                    return
                generated = learning.render_part(plan[index], level)
            state["parts"].append(generated)
        done = len(state["parts"]) == len(plan)
        state.update(status="ready" if done else "queued", elapsed_seconds=round(perf_counter() - started, 2))
        if publish() and not done:
            # Each continuation joins the back of the queue. Other requested levels can start
            # after the current bounded section instead of waiting for the entire module.
            app.state.lessons.submit(create_lesson, doc, module_id, level, version, file, module,
                                     state, plan, started)
            continuation = True
    except Exception as exc:
        if not isinstance(exc, gen.GenerationError):
            logging.exception("Lesson generation failed")
        state.update(status="failed", error=str(exc) if isinstance(exc, gen.GenerationError)
                     else "Could not generate this lesson. Try again.",
                     elapsed_seconds=round(perf_counter() - started, 2))
        publish()
    finally:
        if not continuation:
            with lock:
                lesson_jobs.discard(job)


@app.get("/api/documents/{doc}/modules/{module_id}/lessons/{level}")
def get_lesson(doc: UUID, module_id: str, level: LearningLevel):
    with lock:
        _, module, version, file = lesson_snapshot(doc, module_id, level)
        state = lesson_state(module, level, version, file)
        if state["status"] in ("queued", "generating") and (file, version) not in lesson_jobs:
            state.update(status="failed", error="Generation was interrupted. Resume to continue.")
        return state


@app.post("/api/documents/{doc}/modules/{module_id}/lessons/{level}", status_code=202)
def start_lesson(doc: UUID, module_id: str, level: LearningLevel):
    with lock:
        _, module, version, file = lesson_snapshot(doc, module_id, level)
        state = lesson_state(module, level, version, file)
        job = (file, version)
        if state["status"] == "ready" or job in lesson_jobs:
            return state
        file.parent.mkdir(exist_ok=True)
        state.update(status="queued", error=None)
        save(file, state)
        lesson_jobs.add(job)
        try:
            app.state.lessons.submit(create_lesson, doc, module_id, level, version, file, module, state)
        except RuntimeError:
            lesson_jobs.discard(job)
            raise HTTPException(503, "Lesson worker is unavailable.")
        # Return a snapshot because the worker mutates its state after the lock is released.
        return {**state, "parts": list(state["parts"])}


@app.get("/api/documents/{doc}/pages/{page}/image")
def page_image(doc: UUID, page: int):
    with lock:
        path = folder(doc) / "source.pdf"
        with pymupdf.open(path) as pdf:
            if not 1 <= page <= len(pdf):
                raise HTTPException(404, "PDF page not found.")
            original = pdf[page - 1]
            scale = min(1.5, 1500 / max(original.rect.width, original.rect.height))
            png = original.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    return Response(png, media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/documents/{doc}/evaluation")
def evaluation_dashboard(doc: UUID):
    from evaluation.reporting import dashboard
    folder(doc)
    return dashboard(doc)


@app.get("/api/documents/{doc}/evaluation/export")
def evaluation_export(doc: UUID, format: Literal["json", "csv"]="json"):
    from evaluation.reporting import bundle, csv_export
    folder(doc)
    data = csv_export(doc) if format=="csv" else json.dumps(bundle(doc),indent=2)
    return Response(data,media_type="text/csv" if format=="csv" else "application/json",
                    headers={"Content-Disposition":f'attachment; filename="rag-evaluation-{doc}.{format}"'})


@app.post("/api/documents/{doc}/knowledge/{module_index}/{topic_index}", response_model=gen.Topic)
def expand(doc: UUID, module_index: int, topic_index: int):
    """Expand a single source topic. Keep the original text available on failure."""
    with lock:
        path = folder(doc)
        target = path / "knowledge.json"
        if not target.exists():
            raise HTTPException(409, "Source notes are not ready.")
        notes = read(target)
        if module_index < 0 or topic_index < 0:
            raise HTTPException(404, "Unknown topic.")
        try:
            topic = notes["modules"][module_index]["topics"][topic_index]
        except IndexError:
            raise HTTPException(404, "Unknown topic.")
        if topic.get("generated", True):
            return topic
        ids = set(topic["chunk_ids"])
        batch = [c for c in read(path / "chunks.json") if c["id"] in ids]
        if not inference.acquire(blocking=False):
            raise HTTPException(409, "Ollama is busy. Source notes are still available.")
    try:
        result = gen.topic(batch)
        result.source_chunk_ids = [c["id"] for c in batch]
        with lock:
            folder(doc)
            notes["modules"][module_index]["topics"][topic_index] = result.model_dump()
            save(target, notes)
        return result
    except gen.GenerationError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    finally:
        inference.release()


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["all", "semantic", "keyword", "hybrid"] = "all"
    k: int = Field(default=5, ge=1, le=10)
    module_id: str | None = Field(default=None, max_length=80)
    page: int | None = Field(default=None, ge=1)
    fusion: Literal["rrf", "weighted_rrf", "score"] | None = None
    semantic_weight: float | None = Field(default=None, ge=0, le=1)


@app.post("/api/documents/{doc}/search")
def search(doc: UUID, query: Query):
    with lock:
        path = folder(doc)
        meta = read(path / "meta.json")
        if not meta["chunks"]:
            raise HTTPException(409, "Index unavailable.")
        chunks = load_chunks(path)
        if query.mode != "semantic" and path.name not in indices:
            cache = path / "keywords.json"
            if not cache.exists():
                save(cache, rag.keyword_index(chunks))
            indices[path.name] = read(cache)
        if query.mode != "semantic" and indices[path.name].get("version") != 2:
            indices[path.name] = rag.keyword_index(chunks)
            save(path / "keywords.json", indices[path.name])
        collection = model = None
        if query.mode != "keyword":
            model = rag.encoder()
            collection = db().get_collection(meta.get("collection",path.name), embedding_function=None)
        configured = rag.settings()
        where = {key: value for key,value in dict(module_id=query.module_id,page=query.page).items() if value is not None}
        return rag.rankings(collection, chunks, indices.get(path.name), query.question, model,
                            query.k, query.mode, fusion=query.fusion or configured.get("fusion","rrf"),
                            semantic_weight=query.semantic_weight if query.semantic_weight is not None else configured.get("semantic_weight",.5),
                            where=where or None)


class Turn(BaseModel):
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=1500)
    source_ids: list[str] = Field(default_factory=list, max_length=10)


class ChatQuery(Query):
    history: list[Turn] = Field(default_factory=list, max_length=3)


def chat_evidence(doc, query):
    mode = "hybrid" if query.mode == "all" else query.mode
    follow_up = bool(re.search(r"\b(it|this|that|these|those|them|more|another|continue|expand|elaborate)\b",
                               query.question, re.I))
    terms = query.question
    if follow_up and query.history:
        terms += " " + " ".join(t.question for t in query.history[-2:])
    hits = search(doc, query.model_copy(update={"mode": mode, "question": terms,
                                               "k": max(6,rag.settings().get("top_k",4)) if re.search(r"detail|comprehensive|step.by.step|worked|quiz|compar", query.question, re.I) else rag.settings().get("top_k",4)}))[mode]
    with lock:
        chunks = load_chunks(folder(doc))
        if query.module_id or query.page:
            chunks = [c for c in chunks if (query.module_id is None or c["module_id"]==query.module_id)
                      and (query.page is None or c["page"]==query.page)]
    previous = query.history[-1].source_ids if follow_up and query.history else []
    overview = bool(re.search(
        r"\b(summari[sz]e|summary|overview)\b.*\b(pdf|document|whole|entire)\b"
        r"|\b(summari[sz]e|summary|overview)\b[.!? ]*$", query.question, re.I))
    evidence = rag.tutor_context(chunks, hits, previous, overview)
    return evidence


def reindex_document(doc):
    """Build a replacement collection before switching files. Preserve the original index as backup."""
    import time
    with lock:
        path = folder(doc)
        if path.name in busy:
            raise HTTPException(409,"Document is already processing.")
        busy.add(path.name)
        meta = read(path / "meta.json")
    collection_name = path.name+"-r"+uuid4().hex[:8]
    t = perf_counter()
    backup, committed = None, False
    try:
        pages, sections = rag.extract(path / "source.pdf")
        model = rag.encoder()
        chunks = rag.split(sections,model,len(pages))
        if not chunks:
            raise ValueError("No indexable text.")
        collection = db().create_collection(collection_name,metadata={"hnsw:space":"cosine"},embedding_function=None)
        for i in range(0,len(chunks),64):
            batch = chunks[i:i+64]
            collection.add(ids=[c["id"] for c in batch],documents=[c["text"] for c in batch],
                           embeddings=model.embed_documents([rag.embedding_text(c,model) for c in batch]),
                           metadatas=[{k:c[k] for k in ("page","section","heading","module_id","module_title","level")} for c in batch])
        index = rag.keyword_index(chunks)
        old = read(path / "chunks.json")
        unchanged = [(c["id"],c["page"],c["text"]) for c in old] == [(c["id"],c["page"],c["text"]) for c in chunks]
        notes = read(path / "knowledge.json") if unchanged else source_notes(meta,chunks).model_dump()
        with lock:
            backup = path / "backups" / (time.strftime("%Y%m%d-%H%M%S")+"-"+collection_name[-8:])
            backup.mkdir(parents=True,exist_ok=True)
            for name in ("meta.json","chunks.json","keywords.json","knowledge.json"):
                if (path/name).exists():
                    shutil.copyfile(path/name,backup/name)
            save(path/"chunks.json",chunks)
            save(path/"keywords.json",index)
            save(path/"knowledge.json",notes)
            meta.update(collection=collection_name,chunks=len(chunks),modules=len(notes["modules"]),
                        topics=sum(len(m["topics"]) for m in notes["modules"]),
                        sha256=hashlib.sha256((path/"source.pdf").read_bytes()).hexdigest(),
                        retrieval_settings=rag.settings(),reindex_seconds=perf_counter()-t,
                        prior_index_backup=str(backup),generated_notes_preserved=unchanged)
            save(path/"meta.json",meta)
            indices[path.name] = index
            for key in list(answer_cache):
                if key[0] == path.name:
                    del answer_cache[key]
            committed = True
        return meta
    except Exception:
        if not committed:
            with lock:
                if backup is not None:
                    for name in ("meta.json","chunks.json","keywords.json","knowledge.json"):
                        if (backup/name).exists():
                            shutil.copyfile(backup/name,path/name)
                indices.pop(path.name,None)
                try:
                    db().delete_collection(collection_name)
                except Exception:
                    pass
        raise
    finally:
        with lock:
            busy.discard(path.name)


def answer_key(doc, query):
    with lock:
        path = folder(doc) / "chunks.json"
        stamp = path.stat().st_mtime_ns if path.exists() else 0
    return (str(doc), stamp, query.model_dump_json(),
            os.getenv("OLLAMA_MODEL"), os.getenv("OLLAMA_NUM_CTX"))


def cached_answer(key):
    with lock:
        if key in answer_cache:
            answer_cache.move_to_end(key)
            return answer_cache[key]


def remember_answer(key, result):
    if result.get("fallback") or result.get("partial"):
        return
    with lock:
        answer_cache[key] = result
        answer_cache.move_to_end(key)
        while len(answer_cache) > 32:
            answer_cache.popitem(last=False)


@app.post("/api/documents/{doc}/chat")
def chat(doc: UUID, query: ChatQuery):
    key = answer_key(doc, query)
    result = cached_answer(key)
    if result:
        return result
    evidence = chat_evidence(doc, query)
    if not evidence:
        return dict(answer="I couldn't find relevant information in this PDF.", sources=[])
    if inference.acquire(blocking=False):
        try:
            result = gen.answer(query.question, evidence, [t.model_dump() for t in query.history])
            remember_answer(key, result)
            return result
        except gen.GenerationError as exc:
            reason = str(exc)
        finally:
            inference.release()
    else:
        reason = "Ollama is busy."
    return dict(answer="Retrieved passages only. " + reason, sources=evidence, fallback=True)



@app.post("/api/documents/{doc}/chat/stream")
def chat_stream(doc: UUID, query: ChatQuery):
    key = answer_key(doc, query)
    result = cached_answer(key)
    started = perf_counter()
    evidence = result["sources"] if result else chat_evidence(doc, query)
    retrieval_seconds = round(perf_counter() - started, 3)

    def events():
        def encode(event):
            return json.dumps(event) + "\n"
        yield encode(dict(type="sources", sources=evidence, retrieval_seconds=retrieval_seconds,
                          cached=bool(result)))
        if result:
            yield encode(dict(type="done", **result, cached=True))
            return
        if not evidence:
            yield encode(dict(type="done", answer="I couldn't find relevant information in this PDF.", sources=[]))
            return
        if not inference.acquire(blocking=False):
            yield encode(dict(type="done", answer="Ollama is busy. Here are the matching PDF passages.",
                              sources=evidence, fallback=True))
            return
        try:
            for event in gen.stream_answer(query.question, evidence, [t.model_dump() for t in query.history]):
                if event["type"] == "done":
                    remember_answer(key, {k: v for k, v in event.items() if k != "type"})
                yield encode(event)
        except gen.GenerationError as exc:
            yield encode(dict(type="done", answer="Retrieved passages only. " + str(exc),
                              sources=evidence, fallback=True))
        finally:
            inference.release()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
