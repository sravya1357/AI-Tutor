"""Read-only report exports. An absent measurement is always null or absent."""
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def bundle(document_id):
    directory = ROOT / "reports" / str(document_id)
    files = {}
    for name in ("baseline", "optimized", "selection", "tuning", "performance", "deployment",
                 "answers_baseline", "answers_optimized", "answers_optimized_initial", "source_review"):
        path = directory / (name + ".json")
        if path.exists():
            files[name] = json.loads(path.read_text(encoding="utf8"))
    reviews = files.get("source_review",{}).get("reviews",{})
    for stage in ("baseline","optimized","optimized_initial"):
        for row in files.get("answers_"+stage,{}).get("rows",[]):
            row["manual_review"] = reviews.get(stage,{}).get(row["case_id"])
    return files


def dashboard(document_id):
    files = bundle(document_id)
    return dict(
        available=bool(files), selection=files.get("selection"),
        performance=files.get("performance"), deployment=files.get("deployment"),
        stages={name: {key: value for key,value in files[name].items() if key not in ("rows",)}
                for name in ("baseline", "optimized") if name in files},
        answers={name: files.get("answers_"+name) for name in ("baseline","optimized")},
        questions=json.loads((ROOT / "questions.json").read_text(encoding="utf8"))["cases"] if files else [],
        definitions={
            "precision": "Relevant returned chunks divided by K.",
            "recall": "Relevant returned chunks divided by all anchor-matching gold chunks.",
            "hit_rate": "Fraction of questions with a relevant chunk in the first K results.",
            "mrr": "Mean reciprocal rank of the first relevant chunk, truncated at K.",
            "ndcg": "Normalized discounted gain, truncated at K. Gold relevance grade is 2.",
            "latency": "Combined semantic, BM25 and fusion query time. Warm query-vector cache.",
            "manual": "Manual source checks are separate from model-judged RAGAS scores."})


def csv_export(document_id):
    files = bundle(document_id)
    rows = []
    for stage in ("baseline", "optimized"):
        report = files.get(stage,{})
        if "build" in report:
            rows.append(dict(record_type="processing",stage=stage,
                processing_seconds=report["build"]["processing_seconds"],
                peak_python_rss_mb=report["build"]["memory"]["peak_rss_mb"],
                chunks=report["build"]["chunks"],modules=report["modules"]["module_count"],
                module_limit=report["modules"]["module_limit"]))
        for row in files.get(stage,{}).get("summary",[]):
            rows.append(dict(record_type="retrieval", stage=stage,**row))
        for row in files.get("answers_"+stage,{}).get("rows",[]):
            simple = {key: row.get(key) for key in ("case_id","split","question","answer","error",
                      "response_seconds","first_text_seconds","retrieval_seconds",
                      "reference_citation_precision","context_anchor_precision","citation_id_validity")}
            for key,value in (row.get("ragas") or {}).items():
                simple["ragas_"+key] = value.get("value")
            for key,value in (row.get("manual_review") or {}).items():
                simple["manual_"+key] = value
            rows.append(dict(record_type="answer",stage=stage,**simple))
        for mode,value in files.get("performance",{}).get("stages",{}).get(stage,{}).get("retrieval",{}).items():
            rows.append(dict(record_type="latency",stage=stage,mode=mode,
                             cold_p50_ms=value["cold"]["p50_ms"],
                             warm_p50_ms=value["warm"]["p50_ms"],warm_p95_ms=value["warm"]["p95_ms"]))
    output = io.StringIO(newline="")
    fields = sorted({key for row in rows for key in row})
    if fields:
        writer = csv.DictWriter(output,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # Prevent spreadsheet formulas from executing when a question/answer is exported.
            safe = {k: ("'" + v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v)
                    for k,v in row.items()}
            writer.writerow(safe)
    return output.getvalue()
