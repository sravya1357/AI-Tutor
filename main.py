import json
import logging
import os
import re
import shutil
import hashlib
import asyncio
import psutil
from collections import OrderedDict
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from threading import Lock, RLock
from queue import Queue, Empty, Full
from threading import Event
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
import web_learning
import media_learning
from lesson_queue import LessonExecutor

load_dotenv()
ROOT = Path("data")
lock = RLock()
inference = Lock()
busy = set()
indices = {}
answer_cache = OrderedDict()
lesson_jobs = set()
lesson_live = {}
lesson_prefetch = set()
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


@lru_cache(maxsize=16)
def content_digest(path_string, stamp, size):
    return hashlib.sha256(json.dumps(cached_chunks(path_string, stamp, size), sort_keys=True).encode()).hexdigest()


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
    with ThreadPoolExecutor(max_workers=1) as pool, LessonExecutor() as lessons, ThreadPoolExecutor(max_workers=1) as web:
        app.state.pool = pool
        app.state.lessons = lessons
        cache_dir = ROOT / "web_cache"
        web_learning._search_cache.directory = cache_dir / "evidence"
        app.state.web_lessons = web_learning.WebLessons(web, inference, lessons, cache_dir / "explanations")
        app.state.media = media_learning.MediaLessons(lessons, inference, media_context,
            lambda doc, module, level, expanded: start_lesson(doc, module, level, expanded=expanded), lock)
        try:
            yield
        finally:
            app.state.media.closed = True
            app.state.web_lessons.close()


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
        else:
            chunks = read(path / "chunks.json")
        if not meta["chunks"] or meta.get("restore_index"):
            model = rag.encoder()
            collection = db().get_or_create_collection(path.name, metadata={"hnsw:space": "cosine"},
                                                embedding_function=None)
            for i in range(0, len(chunks), 64):
                update(stage="Indexing passages", progress=30 + int(60*i/len(chunks)))
                batch = chunks[i:i+64]
                texts = [c["text"] for c in batch]
                write_batch = collection.upsert if meta.get("restore_index") else collection.add
                write_batch(ids=[c["id"] for c in batch], documents=texts,
                               embeddings=model.embed_documents([rag.embedding_text(c, model) for c in batch]),
                               metadatas=[{k:c[k] for k in ("page","section","heading","module_id","module_title","level")} for c in batch])
            indices[path.name] = rag.keyword_index(chunks)
            save(path / "keywords.json", indices[path.name])
            update(chunks=len(chunks), progress=90)

        update(stage="Organizing source notes", progress=95)
        knowledge = (gen.Knowledge.model_validate(read(path / "knowledge.json"))
                     if meta.get("restore_index") and (path / "knowledge.json").exists()
                     else source_notes(meta, chunks))
        save(path / "knowledge.json", knowledge.model_dump())
        update(status="ready", stage="Ready", progress=100, restore_index=False, modules=len(knowledge.modules),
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


@app.get("/api/documents/history")
def document_history():
    with lock:
        rows = []
        for file in (ROOT / "history").glob("*/meta.json"):
            if not (file.parent / "source.pdf").exists():
                continue
            meta = read(file)
            rows.append(dict(id=meta["id"], name=meta["name"], pages=meta.get("pages", 0),
                             created=meta["created"], deleted_at=meta.get("deleted_at", file.stat().st_mtime)))
        return sorted(rows, key=lambda row: row["deleted_at"], reverse=True)


@app.get("/api/documents/history/{doc}/pdf")
def archived_pdf(doc: UUID):
    with lock:
        path = ROOT / "history" / str(doc)
        if not (path / "meta.json").exists() or not (path / "source.pdf").exists():
            raise HTTPException(404, "Archived PDF not found.")
        meta = read(path / "meta.json")
        return FileResponse(path / "source.pdf", media_type="application/pdf", filename=meta["name"],
                            content_disposition_type="inline")


@app.delete("/api/documents/history/{doc}")
def permanently_delete_document(doc: UUID):
    with lock:
        archive = ROOT / "history" / str(doc)
        if not (archive / "meta.json").is_file():
            raise HTTPException(404, "Archived PDF not found.")
        # Only the archived directory is eligible; never touch the active library.
        try:
            shutil.rmtree(archive)
        except OSError as exc:
            logging.exception("Could not permanently remove archived PDF %s", doc)
            raise HTTPException(500, "Could not remove the archived PDF. Please retry.") from exc
        return {"deleted": str(doc), "permanent": True}


@app.post("/api/documents/history/{doc}/restore", status_code=202)
def restore_document(doc: UUID):
    with lock:
        archive = ROOT / "history" / str(doc)
        target = ROOT / str(doc)
        if not (archive / "meta.json").is_file() or not (archive / "source.pdf").is_file():
            if (target / "meta.json").is_file() and not archive.exists():
                return dict(read(target / "meta.json"), restored=True)
            raise HTTPException(404, "Archived PDF not found.")
        if target.exists():
            raise HTTPException(409, "A document with this ID is already in your library.")
        meta = read(archive / "meta.json")
        digest = meta.get("sha256") or hashlib.sha256((archive / "source.pdf").read_bytes()).hexdigest()
        for file in ROOT.glob("*/meta.json"):
            active = read(file)
            source = file.parent / "source.pdf"
            active_digest = active.get("sha256") or (hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None)
            if active_digest == digest:
                raise HTTPException(409, "This PDF is already in your library. Its archived copy is still in History.")
        # Move the whole directory: lessons, audio, slides and progress keep their IDs.
        archive.rename(target)
        meta.pop("deleted_at", None)
        meta.update(sha256=digest, collection=str(doc), restore_index=True)
        if not (target / "chunks.json").exists():
            meta["chunks"] = 0
        return dict(enqueue(target, meta), restored=True)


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
        archive = ROOT / "history" / path.name
        if archive.exists():
            raise HTTPException(409, "This PDF is already in history.")
        meta = read(path / "meta.json")
        collections = [c.name if hasattr(c,"name") else c for c in db().list_collections()]
        for name in collections:
            if name == path.name or name.startswith(path.name+"-r"):
                db().delete_collection(name)
        indices.pop(path.name, None)
        archive.parent.mkdir(exist_ok=True)
        # Move within the data directory so the original PDF and saved study
        # files remain intact while the document leaves the active library.
        path.rename(archive)
        import time
        save(archive / "meta.json", dict(meta, status="archived", deleted_at=time.time()))
        return {"deleted": str(doc), "archived": True}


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


def lesson_snapshot(doc, module_id, level, expanded=False):
    path = folder(doc)
    notes = path / "knowledge.json"
    if not notes.exists():
        raise HTTPException(409, "The document's modules are still being prepared.")
    module = next((m for m in read(notes)["modules"] if m["module_id"] == module_id), None)
    if module is None:
        raise HTTPException(404, "Module not found.")
    stat = (path / "chunks.json").stat()
    structure = [(t["title"], t.get("source_chunk_ids") or t["chunk_ids"]) for t in module["topics"]]
    content = content_digest(str(path / "chunks.json"), stat.st_mtime_ns, stat.st_size)
    signature = [
        str(doc), module_id, content, module["title"], structure, learning.REVISION,
        gen.configuration(level),
    ]
    if not expanded:
        signature.append("concise-v5")
    version = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    suffix = "" if expanded else "-concise"
    file = path / "lessons" / f"{hashlib.sha256(module_id.encode()).hexdigest()}-{level}{suffix}.json"
    return path, dict(module, expanded=expanded), version, file


def lesson_state(module, level, version, file):
    if (file, version) in lesson_live:
        return lesson_live[file, version]
    try:
        stored = read(file) if file.exists() else {}
    except (OSError, ValueError):
        stored = {}
    if stored.get("version") == version:
        return stored
    return dict(version=version, level=level, expanded=module.get("expanded", False), status="idle", parts=[], total=0,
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


def web_lesson_context(doc, module_id, level, expanded=False):
    path, module, version, _ = lesson_snapshot(doc, module_id, level, expanded)
    module = dict(module, expanded=expanded)
    notes = path / "knowledge.json"
    if notes.exists():
        knowledge = read(notes)
        preceding = []
        for candidate in knowledge["modules"]:
            if candidate["module_id"] == module_id:
                break
            preceding.append(candidate)
        parent = next((m["title"] for m in reversed(preceding)
                       if re.match(r"(?i)^(unit|chapter|part)\b", m["title"])), knowledge.get("subject", ""))
        module = dict(module, parent_topic=parent)
    key = (str(doc), module_id, level, version, web_learning.REVISION)
    chunks = [c for c in load_chunks(path) if c["module_id"] == module_id]
    return key, module, chunks


@app.get("/api/documents/{doc}/modules/{module_id}/web/{level}")
def get_web_lesson(doc: UUID, module_id: str, level: LearningLevel, expanded: bool = False):
    with lock:
        key, _, _ = web_lesson_context(doc, module_id, level, expanded)
    return app.state.web_lessons.status(key)


@app.post("/api/documents/{doc}/modules/{module_id}/web/{level}", status_code=202)
def start_web_lesson(doc: UUID, module_id: str, level: LearningLevel, regenerate: bool = False, expanded: bool = False):
    with lock:
        key, module, chunks = web_lesson_context(doc, module_id, level, expanded)
        if not expanded and not regenerate and app.state.web_lessons.status(key).get("status") == "idle":
            full_key, _, _ = web_lesson_context(doc, module_id, level, True)
            cached = app.state.web_lessons.status(full_key)
            if cached.get("status") in ("ready", "partial"):
                app.state.web_lessons.cache.put(key, cached, web_learning.setting("WEB_EXPLANATION_CACHE_TTL",86400,30,604800))
    return app.state.web_lessons.start(key, module, level, chunks, regenerate=regenerate)


def state_stream(reader):
    async def events():
        previous = None
        while True:
            with lock:
                state = reader()
                line = json.dumps(state, ensure_ascii=False) + "\n"
            if line != previous:
                yield line
                previous = line
            if state["status"] not in ("queued", "generating", "waiting", "searching", "preparing", "ranking", "cancelling"):
                return
            await asyncio.sleep(.15)
    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/documents/{doc}/modules/{module_id}/web/{level}/stream")
def stream_web_lesson(doc: UUID, module_id: str, level: LearningLevel, expanded: bool = False):
    with lock:
        key, _, _ = web_lesson_context(doc, module_id, level, expanded)
    return state_stream(lambda: app.state.web_lessons.status(key))


def create_lesson(doc, module_id, level, version, file, module, state, plan=None, started=None):
    job = (file, version)
    started = perf_counter() if started is None else started
    continuation = False
    paused = False
    section_metrics = {}

    def progress(update):
        with lock:
            if update.get("recovery"):
                state["recovering"] = True
            if update.get("draft"):
                state["draft"] = dict(update["draft"], topic_index=plan[len(state["parts"])]["topic_index"])
            metrics = update.get("timings", {})
            section_metrics.update(metrics)
            timings = state.setdefault("timings", {})
            for key, value in metrics.items():
                if key in ("first_token_seconds", "first_text_seconds"):
                    timings.setdefault(key, value)
                else:
                    timings[key] = value
            if metrics.get("first_text_seconds") is not None:
                state["timings"].setdefault("request_first_text_seconds", round(perf_counter()-started, 4))
            state["memory_rss_mib"] = round(psutil.Process().memory_info().rss / 2**20, 2)

    def publish():
        with lock:
            try:
                latest = lesson_snapshot(doc, module_id, level, module.get("expanded", False))[2]
            except HTTPException:
                return False
            if latest != version:
                return False
            save(file, state)
            return True

    try:
        if plan is None:
            with lock:
                path, _, latest, _ = lesson_snapshot(doc, module_id, level, module.get("expanded", False))
                if latest != version:
                    return
                chunks = [c for c in load_chunks(path) if c["module_id"] == module_id]

            def retrieve(question):
                return search(doc, Query(question=question, mode="hybrid", k=10, module_id=module_id))["hybrid"]

            plan = state.get("recovery_plan") or learning.plan(module, chunks, level, retrieve)
            if state.get("recovery_plan"):
                originals = {chunk["id"]: chunk for chunk in chunks}
                for part in plan:
                    restored = []
                    for chunk in part["chunks"]:
                        source = originals.get(chunk["id"])
                        if source is None or chunk["text"] not in source["text"]:
                            raise gen.GenerationError("The saved lesson no longer matches its PDF sources.", 422)
                        restored.append(dict(source, text=chunk["text"]))
                    part["chunks"] = restored
            plan = [dict(part, expanded=module.get("expanded", False)) for part in plan]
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
        if index < len(plan) and state.get("resume_section") == index:
            pieces = learning.split_for_recovery(plan[index])
            if pieces:
                pieces = [dict(piece, resume_from_limit=True) for piece in pieces]
                plan[index:index+1] = pieces
                state.update(recovery_plan=plan, total=len(plan))
            else:
                plan[index] = dict(plan[index], resume_from_limit=True)
        if index < len(plan):
            plan[index] = dict(plan[index], automatic_section_recovery=True)
        if index < len(plan) and job == app.state.lessons.focus:
            state.update(status="queued")
            with inference:
                state.update(status="generating")
                state.setdefault("timings", {}).setdefault("queue_seconds", round(perf_counter()-started,4))
                if not publish():
                    return
                generated = learning.render_part(plan[index], level, on_progress=progress)
            generated["timings"] = section_metrics
            state["parts"].append(generated)
            state.setdefault("timings", {})["generation_seconds"] = round(sum(
                p.get("timings", {}).get("generation_seconds", 0) for p in state["parts"]),4)
            state.pop("draft", None)
            state.pop("recovering", None)
            state.pop("resume_section", None)
        done = len(state["parts"]) == len(plan)
        with lock:
            paused = not done and (job in lesson_prefetch or job != app.state.lessons.focus)
            state.update(status="ready" if done else "paused" if paused else "queued",
                         elapsed_seconds=round(perf_counter() - started, 2))
            if done:
                logging.info("PDF lesson completed module=%r level=%s elapsed=%s timings=%s rss_mib=%s",
                             module["title"], level, state["elapsed_seconds"], state.get("timings"), state.get("memory_rss_mib"))
            published = publish()
            if published:
                app.state.media.lesson_updated(doc, module_id, level, module.get("expanded", False))
            if published and not done and not paused:
                app.state.lessons.submit_key(job, 1, create_lesson, doc, module_id, level, version, file, module,
                                             state, plan, started)
                continuation = True
            if paused:
                lesson_jobs.discard(job)
                lesson_prefetch.discard(job)
                lesson_live.pop(job, None)
    except Exception as exc:
        if isinstance(exc, gen.GenerationError) and exc.code == "output_limit" and plan:
            index = len(state["parts"])
            pieces = learning.split_for_recovery(plan[index]) if index < len(plan) else []
            if pieces:
                pieces = [dict(piece, resume_from_limit=True) for piece in pieces]
                plan[index:index+1] = pieces
                state.update(status="queued", error=None, recovering=True, recovery_plan=plan, total=len(plan))
                state.pop("draft", None)
                state.setdefault("timings", {})["section_splits"] = state.get("timings", {}).get("section_splits", 0)+1
                if publish():
                    try:
                        app.state.lessons.submit_key(job, 1, create_lesson, doc, module_id, level, version, file, module, state, plan, started)
                        continuation = True
                        return
                    except RuntimeError as queue_error:
                        exc = gen.GenerationError(str(queue_error), 503)
        if not isinstance(exc, gen.GenerationError):
            logging.exception("Lesson generation failed")
        state.update(status="failed", error=str(exc) if isinstance(exc, gen.GenerationError)
                     else "Could not generate this lesson. Try again.",
                     error_code=getattr(exc, "code", None),
                     elapsed_seconds=round(perf_counter() - started, 2))
        state.pop("draft", None)
        state.pop("recovering", None)
        if publish():
            app.state.media.lesson_updated(doc, module_id, level, module.get("expanded", False))
    finally:
        if not continuation and not paused:
            with lock:
                lesson_jobs.discard(job)
                lesson_prefetch.discard(job)
                lesson_live.pop(job, None)


@app.get("/api/documents/{doc}/modules/{module_id}/lessons/{level}")
def get_lesson(doc: UUID, module_id: str, level: LearningLevel, expanded: bool = False):
    started = perf_counter()
    with lock:
        _, module, version, file = lesson_snapshot(doc, module_id, level, expanded)
        state = lesson_state(module, level, version, file)
        if state["status"] in ("queued", "generating") and (file, version) not in lesson_jobs:
            state.update(status="failed", error="Generation was interrupted. Resume to continue.")
        return dict(state, cached=state["status"] == "ready", cache_hit_seconds=round(perf_counter()-started,6))


def media_context(doc, module_id, level, expanded):
    with lock:
        path, module, version, file = lesson_snapshot(doc, module_id, level, expanded)
        return path, lesson_state(module, level, version, file), (file, version)


@app.get("/api/documents/{doc}/modules/{module_id}/media/{kind}/{level}")
def get_media(doc: UUID, module_id: str, kind: Literal["audio", "slides"], level: LearningLevel,
              expanded: bool = False, language: Literal["en", "te", "hi"] = "en"):
    return app.state.media.get(doc, module_id, level, kind, expanded, language)


@app.post("/api/documents/{doc}/modules/{module_id}/media/{kind}/{level}", status_code=202)
def prepare_media(doc: UUID, module_id: str, kind: Literal["audio", "slides"], level: LearningLevel,
                  expanded: bool = False, language: Literal["en", "te", "hi"] = "en", owner: UUID | None = None):
    try:
        return app.state.media.prepare(doc, module_id, level, kind, expanded, language, owner=owner)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/documents/{doc}/modules/{module_id}/media/{kind}/{level}/pause")
def pause_media(doc: UUID, module_id: str, kind: Literal["audio", "slides"], level: LearningLevel,
                expanded: bool = False, language: Literal["en", "te", "hi"] = "en", owner: UUID | None = None):
    return app.state.media.pause(doc, module_id, level, kind, expanded, language, owner=owner)


@app.get("/api/documents/{doc}/media/{artifact}/{name}")
def media_file(doc: UUID, artifact: str, name: str):
    # All filenames are server-issued. Never accept paths or arbitrary exports.
    if not re.fullmatch(r"[a-f0-9]{64}", artifact) or not re.fullmatch(r"(?:\d+\.wav|lesson\.wav|lesson\.pptx|transcript\.txt|materials\.zip)", name):
        raise HTTPException(404, "Media file not found.")
    with lock:
        directory = folder(doc) / "media" / artifact
        state = media_learning.read(directory / "manifest.json")
        if not state:
            raise HTTPException(404, "Media file not found.")
        if name.endswith((".pptx", ".txt", ".zip")):
            if state["status"] != "ready":
                raise HTTPException(409, "Finish preparing the module before downloading.")
            if name == "lesson.pptx" and state["kind"] != "slides" or name == "transcript.txt" and state["kind"] != "audio":
                raise HTTPException(404, "This format is not available for this artifact.")
            media_learning.export_artifact(directory, state, {"lesson.pptx": "pptx", "transcript.txt": "transcript", "materials.zip": "zip"}[name])
        file = directory / name
        if not file.exists():
            raise HTTPException(404, "Audio is not prepared yet.")
        return FileResponse(file, media_type="audio/wav" if name.endswith(".wav") else None,
                            filename=name, content_disposition_type="inline" if name.endswith(".wav") else "attachment",
                            headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.get("/api/documents/{doc}/illustrations/{asset}")
def slide_illustration(doc: UUID, asset: str):
    if not re.fullmatch(r"[a-f0-9]{64}\.png", asset):
        raise HTTPException(404, "Illustration not found.")
    file = folder(doc) / "media" / "illustrations" / asset
    if not file.is_file():
        raise HTTPException(404, "Illustration not found.")
    return FileResponse(file, media_type="image/png", headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.get("/api/documents/{doc}/modules/{module_id}/lessons/{level}/stream")
def stream_lesson(doc: UUID, module_id: str, level: LearningLevel, expanded: bool = False):
    get_lesson(doc, module_id, level, expanded)  # Validate before opening a successful stream.
    return state_stream(lambda: get_lesson(doc, module_id, level, expanded))


@app.post("/api/documents/{doc}/modules/{module_id}/lessons/{level}", status_code=202)
def start_lesson(doc: UUID, module_id: str, level: LearningLevel, prefetch: bool = False, expanded: bool = False):
    with lock:
        _, module, version, file = lesson_snapshot(doc, module_id, level, expanded)
        state = lesson_state(module, level, version, file)
        if state["status"] == "failed" and (state.get("error_code") == "output_limit" or "length limit" in (state.get("error") or "")):
            state.update(resume_section=len(state["parts"]), recovering=True)
        if not expanded and state["status"] == "idle":
            _, full_module, full_version, full_file = lesson_snapshot(doc, module_id, level, True)
            full = lesson_state(full_module, level, full_version, full_file)
            if full["status"] == "ready":
                file.parent.mkdir(exist_ok=True)
                state = dict(full, version=version, expanded=False)
                save(file, state)
        job = (file, version)
        if not prefetch:
            app.state.media.deactivate()
            lesson_prefetch.discard(job)
            app.state.lessons.prioritize(job)
        if state["status"] == "ready" or job in lesson_jobs or (prefetch and state["parts"]):
            return state
        # Retain compatibility with old clients without speculative generation.
        if prefetch:
            return state
        file.parent.mkdir(exist_ok=True)
        state.update(status="queued", error=None, error_code=None)
        save(file, state)
        lesson_jobs.add(job)
        lesson_live[job] = state
        if prefetch:
            lesson_prefetch.add(job)
        try:
            app.state.lessons.submit_key(job, 2 if prefetch else 1, create_lesson, doc, module_id, level, version, file, module, state, None, perf_counter())
        except RuntimeError as exc:
            lesson_jobs.discard(job)
            lesson_prefetch.discard(job)
            lesson_live.pop(job, None)
            state.update(status="failed", error=str(exc))
            save(file, state)
            raise HTTPException(503, str(exc))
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
    try:
        result = queued_inference(gen.topic, batch)
        result.source_chunk_ids = [c["id"] for c in batch]
        with lock:
            folder(doc)
            notes["modules"][module_index]["topics"][topic_index] = result.model_dump()
            save(target, notes)
        return result
    except gen.GenerationError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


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


def queued_inference(function, *args):
    """HTTP handlers wait outside the single worker, never while holding a lock."""
    def run():
        with inference:
            return function(*args)
    try:
        return app.state.lessons.submit_key(None, 1, run).result()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/documents/{doc}/chat")
def chat(doc: UUID, query: ChatQuery):
    key = answer_key(doc, query)
    result = cached_answer(key)
    if result:
        return result
    evidence = chat_evidence(doc, query)
    if not evidence:
        return dict(answer="I couldn't find relevant information in this PDF.", sources=[])
    try:
        result = queued_inference(gen.answer, query.question, evidence, [t.model_dump() for t in query.history])
        remember_answer(key, result)
        return result
    except gen.GenerationError as exc:
        reason = str(exc)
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
        messages, cancelled = Queue(maxsize=32), Event()
        def publish(event):
            while not cancelled.is_set():
                try:
                    messages.put(event, timeout=.1)
                    return
                except Full:
                    pass
        def generate():
            if cancelled.is_set():
                return
            try:
                with inference:
                    for event in gen.stream_answer(query.question, evidence, [t.model_dump() for t in query.history]):
                        if cancelled.is_set():
                            break
                        if event["type"] == "done":
                            remember_answer(key, {k: v for k, v in event.items() if k != "type"})
                        publish(event)
            except gen.GenerationError as exc:
                publish(dict(type="done", answer="Retrieved passages only. " + str(exc), sources=evidence, fallback=True))
            finally:
                publish(None)
        try:
            future = app.state.lessons.submit_key(None, 1, generate)
        except RuntimeError as exc:
            yield encode(dict(type="done", answer="Retrieved passages only. " + str(exc), sources=evidence, fallback=True))
            return
        waiting_sent = False
        last_heartbeat = perf_counter()
        try:
            while True:
                try:
                    event = messages.get(timeout=.25)
                except Empty:
                    if not future.running() and not waiting_sent:
                        yield encode(dict(type="waiting", message="Waiting for model availability"))
                        waiting_sent = True
                    if perf_counter() - last_heartbeat >= 1:
                        yield encode(dict(type="heartbeat"))
                        last_heartbeat = perf_counter()
                    if future.done():
                        future.result()
                        break
                    continue
                if event is None:
                    break
                yield encode(event)
        finally:
            cancelled.set()
            future.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
