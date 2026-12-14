"""Resumable Qwen answer measurements. Reference proxies are not RAGAS scores."""
import time

import psutil
from dotenv import load_dotenv

from evaluation.harness import HERE, baseline_module, build, dataset, gold_chunks, read, write

DEFAULT_SAMPLE = ("q02", "q12", "q24", "q40")


def ollama_rss():
    total = 0
    count = 0
    for process in psutil.process_iter(["name"]):
        try:
            if "ollama" in (process.info["name"] or "").lower():
                total += process.memory_info().rss
                count += 1
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass
    return dict(processes=count, rss_mb=total / 2**20 if count else None,
                note="Sum of Ollama process RSS at sample boundary; shared pages may be counted more than once.")


def run_answers(document, stage, sample=DEFAULT_SAMPLE):
    load_dotenv()
    import generation
    import pipeline
    data = dataset(document)
    cases = [c for c in data["cases"] if c["id"] in sample]
    if stage == "baseline":
        module, generator = baseline_module(), baseline_module("generation")
        chunks, collection, _ = build(document, "baseline", module)
        config, k, kwargs = None, 4, {}
    else:
        selected = read(HERE / "reports" / document.name / "selection.json")
        module, generator = pipeline, generation
        config, k, kwargs = selected["chunk_config"], selected["k"], selected["retrieval_kwargs"]
        chunks, collection, _ = build(document, selected["label"], module, config)
    target = HERE / "reports" / document.name / ("answers_" + stage + ".json")
    report = read(target) if target.exists() else dict(stage=stage, sample_ids=list(sample), rows=[])
    report.setdefault("failed_attempts", []).extend(r for r in report["rows"] if r.get("error"))
    report["rows"] = [r for r in report["rows"] if not r.get("error")]
    completed = {r["case_id"] for r in report["rows"]}
    index = module.keyword_index(chunks)
    for case in cases:
        if case["id"] in completed:
            continue
        print(stage, "answer", case["id"], flush=True)
        t = time.perf_counter()
        hits = module.rankings(collection, chunks, index, case["question"], module.encoder(), k,
                               mode="hybrid", **kwargs)["hybrid"]
        evidence = module.tutor_context(chunks, hits)
        retrieval_s = time.perf_counter()-t
        first, final = None, None
        before = ollama_rss()
        t = time.perf_counter()
        error = None
        try:
            for event in generator.stream_answer(case["question"], evidence):
                if event["type"] == "answer" and first is None:
                    first = time.perf_counter()-t
                if event["type"] == "done":
                    final = event
                    if first is None and event.get("answer"):
                        first = time.perf_counter()-t
        except generator.GenerationError as exc:
            error = str(exc)
        seconds = time.perf_counter()-t
        gold, _ = gold_chunks(case, chunks)
        cited = final["sources"] if final else []
        report["rows"].append(dict(
            case_id=case["id"], split=case["split"], question=case["question"],
            reference=case["ground_truth"], references=case["evidence"],
            answer=final["answer"] if final else None, error=error,
            partial=final.get("partial",False) if final else False,
            retrieval_seconds=retrieval_s, first_text_seconds=first, response_seconds=seconds,
            sources=cited, contexts=evidence, ollama_rss_before=before, ollama_rss_after=ollama_rss(),
            reference_citation_precision=sum(c["id"] in gold for c in cited)/len(cited) if cited else 0,
            context_anchor_precision=sum(c["id"] in gold for c in evidence)/len(evidence) if evidence else 0,
            citation_id_validity=sum(c["id"] in {e["id"] for e in evidence} for c in cited)/len(cited) if cited else 0,
            manual_review=None, ragas=None))
        write(target, report)
        print("saved", case["id"], round(seconds,2), "seconds", "error",error,flush=True)
    return report
