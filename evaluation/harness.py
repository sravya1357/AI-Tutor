"""Reproducible local retrieval experiments, separated tuning and test stages."""
import hashlib
import importlib.util
import json
import math
import os
import platform
import threading
import time
from pathlib import Path
from statistics import mean

import chromadb
import numpy as np
import psutil
from chromadb.config import Settings

from evaluation.metrics import aggregate, gold_chunks, retrieval_metrics

HERE = Path(__file__).resolve().parent
DATASET = HERE / "questions.json"
KS = (1, 2, 3, 4, 5, 8, 10)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_module(name="pipeline"):
    spec = importlib.util.spec_from_file_location("baseline_" + name, HERE / "baseline" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset(document):
    data = read(DATASET)
    if sha(document / "source.pdf") != data["pdf_sha256"]:
        raise ValueError("This question set labels a different PDF. Create document-specific labels first.")
    return data


class MemorySampler:
    """Peak RSS of this process, sampled every 50 ms. Includes imported models."""
    def __enter__(self):
        self.initial = self.peak = psutil.Process().memory_info().rss
        self.stop = threading.Event()
        def sample():
            while not self.stop.wait(.05):
                self.peak = max(self.peak, psutil.Process().memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        self.stop.set()
        self.thread.join()
        self.result = {"start_rss_mb": self.initial / 2**20, "peak_rss_mb": self.peak / 2**20,
                       "peak_delta_mb": max(0, self.peak-self.initial) / 2**20,
                       "scope": "evaluation Python process RSS, 50 ms sampling; excludes separate Ollama process"}


def build(document, label, module, config=None):
    work = HERE / "work" / document.name
    output = work / label
    output.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(work / "chroma"),
                                     settings=Settings(anonymized_telemetry=False))
    if (output / "build.json").exists():
        return read(output / "chunks.json"), client.get_collection(label, embedding_function=None), read(output / "build.json")
    t = time.perf_counter()
    with MemorySampler() as memory:
        model = module.encoder()
        t0 = time.perf_counter()
        pages, sections = module.extract(document / "source.pdf")
        chunks = module.split(sections, model, len(pages), config=config) if config else module.split(sections, model, len(pages))
        split_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        vectors = model.embed_documents([module.embedding_text(c, model) for c in chunks])
        embedding_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        # A failed earlier build can leave a collection without a committed build.json.
        if label in [c.name for c in client.list_collections()]:
            client.delete_collection(label)
        collection = client.create_collection(label, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i+64]
            collection.add(ids=[c["id"] for c in batch], embeddings=vectors[i:i+64],
                           documents=[c["text"] for c in batch],
                           metadatas=[{k: c[k] for k in ("page", "section", "module_id")} for c in batch])
        index_seconds = time.perf_counter() - t0
    result = dict(label=label, config=config, chunks=len(chunks), pages=len(pages),
                  split_seconds=split_seconds, embedding_seconds=embedding_seconds,
                  index_seconds=index_seconds, processing_seconds=time.perf_counter()-t,
                  memory=memory.result,
                  max_embedding_tokens=max(len(model.tokenizer.encode(module.embedding_text(c, model)).ids) for c in chunks))
    write(output / "chunks.json", chunks)
    write(output / "build.json", result)
    return chunks, collection, result


def measure(cases, chunks, collection, module, configs):
    model = module.encoder()
    index = module.keyword_index(chunks)
    results = []
    for case in cases:
        gold, missing = gold_chunks(case, chunks)
        if missing:
            raise ValueError(f"{case['id']}: evidence anchors lost by chunking: {missing}")
        for config in configs:
            # Query embedding cache is cleared for the cold-query timing only.
            if hasattr(model.embed_query, "cache_clear"):
                model.embed_query.cache_clear()
            if hasattr(model, "document_cache"):
                model.document_cache.pop(case["question"], None)
            t = time.perf_counter()
            kwargs = config.get("kwargs", {})
            groups = module.rankings(collection, chunks, index, case["question"], model, 10, **kwargs)
            elapsed = (time.perf_counter()-t)*1000
            t = time.perf_counter()
            module.rankings(collection, chunks, index, case["question"], model, 10, **kwargs)
            warm = (time.perf_counter()-t)*1000
            for mode, hits in groups.items():
                name = config["name"] if mode == "hybrid" else mode
                if mode != "hybrid" and config["name"] != configs[0]["name"]:
                    continue
                ids = [c["id"] for c in hits]
                for k in KS:
                    results.append(dict(case_id=case["id"], split=case["split"], mode=name, k=k,
                                        metrics=retrieval_metrics(ids, gold, k),
                                        gold=gold, retrieved=ids[:k],
                                        pages=[c["page"] for c in hits[:k]],
                                        cold_query_ms=elapsed, warm_query_ms=warm))
    return results


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["split"], row["mode"], row["k"])
        groups.setdefault(key, []).append(row)
    return [dict(split=s, mode=m, k=k, count=len(rs), **aggregate([r["metrics"] for r in rs]),
                 cold_query_p50_ms=float(np.median([r["cold_query_ms"] for r in rs])),
                 warm_query_p50_ms=float(np.median([r["warm_query_ms"] for r in rs])),
                 warm_query_p95_ms=float(np.percentile([r["warm_query_ms"] for r in rs],95)))
            for (s,m,k), rs in groups.items()]


def module_audit(chunks, module, pages):
    import main
    groups = {}
    for c in chunks:
        groups.setdefault(c["module_id"], []).append(c)
    model = module.encoder()
    scores = []
    for rows in groups.values():
        titles = list(dict.fromkeys(c["heading"] for c in rows))
        vectors = np.asarray(model.embed_documents(titles))
        centroid = vectors.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        scores.extend(float(v @ centroid) for v in vectors)
    fingerprints = [" ".join(c["text"].casefold().split()) for c in chunks]
    notes = main.source_notes(dict(id="evaluation", name="DAA - Unit 1.pdf"), chunks)
    assignments = [key for m in notes.modules for topic in m.topics for key in topic.source_chunk_ids]
    return dict(module_count=len(groups), module_limit=module.module_limit(pages),
                respects_limit=len(groups) <= module.module_limit(pages),
                chunk_assignment_coverage=sum(len(rs) for rs in groups.values()) / len(chunks),
                topic_count=sum(len(m.topics) for m in notes.modules),
                topic_chunk_coverage=len(set(assignments)) / len(chunks),
                duplicate_topic_assignments=len(assignments)-len(set(assignments)),
                exact_duplicate_chunk_rate=1-len(set(fingerprints))/len(chunks),
                heading_centroid_similarity_mean=mean(scores),
                coherence_note="Embedding-based heading similarity is a proxy, not a human coherence score.",
                modules=[dict(id=key, title=rs[0]["module_title"], pages=sorted({c["page"] for c in rs}),
                              headings=list(dict.fromkeys(c["heading"] for c in rs))) for key,rs in groups.items()])


def report_base(document):
    data = dataset(document)
    return dict(schema_version=1, document_id=document.name, document_name=data["document_name"],
                pdf_sha256=data["pdf_sha256"], dataset_sha256=sha(DATASET),
                recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 logical_cpus=os.cpu_count(), physical_cpus=psutil.cpu_count(logical=False)),
                metrics_definition="Macro mean. P@K divides by K, R@K by all anchor-matching gold chunks. "
                "MRR and NDCG are truncated at K. Gold chunks have grade 2. Incomplete result lists count missing slots as nonrelevant. "
                "Cold-query timing clears query-vector cache but retains loaded models/OS cache. "
                "Combined retrieval timings include semantic and keyword retrieval together, not isolated mode timings.",
                limitations=["One 90-page teaching PDF. Shared topics across splits.",
                             "Anchor-based chunk recall changes with chunk boundaries and overlap.",
                             "Text labels exclude image-only diagrams. No confidence interval establishes generalization."])


def source_audit(document, chunks):
    import re
    import pymupdf
    checks = []
    image_only = []
    with pymupdf.open(document / "source.pdf") as pdf:
        for number,page in enumerate(pdf,1):
            words = set(re.findall(r"\w+",page.get_text().casefold()))
            indexed = set(re.findall(r"\w+"," ".join(c["text"] for c in chunks if c["page"]==number).casefold()))
            if words:
                checks.append(len(words & indexed)/len(words))
            if len(words)<12 and page.get_images():
                image_only.append(number)
    return dict(mean_page_unique_word_coverage=mean(checks),image_dominated_pages=image_only,
                note="Word coverage measures extracted text only. It does not verify diagrams or mathematical image content.")


def run_baseline(document):
    data = dataset(document)
    module = baseline_module()
    chunks, collection, build_info = build(document, "baseline", module)
    rows = measure(data["cases"], chunks, collection, module, [dict(name="hybrid")])
    result = dict(**report_base(document), stage="baseline", build=build_info,
                  summary=summarize(rows), rows=rows,
                  modules=module_audit(chunks,module,build_info["pages"]))
    write(HERE / "reports" / document.name / "baseline.json", result)
    print("Baseline saved. Tuning summary only:", flush=True)
    print(json.dumps([r for r in result["summary"] if r["split"]=="tuning" and r["k"]==3],indent=2),flush=True)
    return result


def run_tuning(document):
    import pipeline
    if not (HERE / "reports" / document.name / "baseline.json").exists():
        raise ValueError("Record the baseline before tuning.")
    cases = [c for c in dataset(document)["cases"] if c["split"] == "tuning"]
    chunk_options = [
        dict(chunk_tokens=256, chunk_overlap=0, semantic_percentile=95),
        dict(chunk_tokens=160, chunk_overlap=0, semantic_percentile=90),
        dict(chunk_tokens=192, chunk_overlap=24, semantic_percentile=90),
        dict(chunk_tokens=224, chunk_overlap=32, semantic_percentile=95),
    ]
    methods = [dict(name="rrf", kwargs=dict(fusion="rrf", semantic_weight=.5))]
    for method in ("weighted_rrf", "score"):
        for weight in (.25, .5, .75):
            methods.append(dict(name=f"{method}_{weight}", kwargs=dict(fusion=method, semantic_weight=weight)))
    experiments = []
    candidates = []
    for i, config in enumerate(chunk_options):
        label = f"tuning-{i}"
        print("Tuning",label,config,flush=True)
        chunks, collection, info = build(document, label, pipeline, config)
        rows = measure(cases, chunks, collection, pipeline, methods)
        summary = summarize(rows)
        experiments.append(dict(label=label, config=config, build=info, summary=summary, rows=rows))
        for row in summary:
            if row["mode"] in ("semantic", "keyword"):
                continue
            if row["k"] not in (2,3,4,5,8):
                continue
            # Fixed before running the sweep. Reward coverage and ranking, penalize
            # context size modestly. Never inspect test questions for selection.
            utility = .45*row["recall"] + .35*row["ndcg"] + .2*row["mrr"] - .008*row["k"]
            candidates.append((utility, -row["k"], -info["chunks"], label, config, row))
    best = max(candidates, key=lambda c:c[:3])
    utility, _, _, label, config, row = best
    kwargs = next(m["kwargs"] for m in methods if m["name"] == row["mode"])
    selected = dict(label=label, chunk_config=config, k=row["k"], retrieval_kwargs=kwargs,
                    tuning_metrics=row, selection_utility=utility,
                    selection_rule=".45 recall + .35 NDCG + .20 MRR - .008 K, tuning only; ties prefer smaller K then fewer chunks",
                    dataset_sha256=sha(DATASET), tuning_case_ids=[c["id"] for c in cases],
                    locked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    write(HERE / "reports" / document.name / "tuning.json", dict(experiments=experiments, selection=selected))
    write(HERE / "reports" / document.name / "selection.json", selected)
    print("Locked selection:",json.dumps(selected,indent=2),flush=True)
    return selected


def run_test(document):
    import pipeline
    selected = read(HERE / "reports" / document.name / "selection.json")
    if selected["dataset_sha256"] != sha(DATASET):
        raise ValueError("Dataset changed after parameter selection.")
    chunks, collection, info = build(document,selected["label"],pipeline,selected["chunk_config"])
    methods = [
        dict(name="hybrid",kwargs=dict(fusion="rrf",semantic_weight=.5)),
        dict(name="weighted_rrf",kwargs=dict(fusion="weighted_rrf",semantic_weight=selected["retrieval_kwargs"]["semantic_weight"])),
        dict(name="score",kwargs=dict(fusion="score",semantic_weight=selected["retrieval_kwargs"]["semantic_weight"])),
        dict(name="selected",kwargs=selected["retrieval_kwargs"]),
    ]
    rows = measure(dataset(document)["cases"],chunks,collection,pipeline,methods)
    report = dict(**report_base(document),stage="optimized", selection=selected,build=info,
                  summary=summarize(rows),rows=rows,modules=module_audit(chunks,pipeline,info["pages"]))
    write(HERE / "reports" / document.name / "optimized.json",report)
    print("Held-out summary at selected K:",flush=True)
    print(json.dumps([r for r in report["summary"] if r["split"]=="test" and r["k"]==selected["k"]],indent=2),flush=True)
    return report


def promote(document):
    """Write only the settings selected from tuning; never choose from test scores."""
    chosen = read(HERE / "reports" / document.name / "selection.json")
    write(HERE.parent / "retrieval_config.json", dict(
        **chosen["chunk_config"], **chosen["retrieval_kwargs"], top_k=chosen["k"],
        source_dataset_sha256=chosen["dataset_sha256"], selection_document=document.name))
