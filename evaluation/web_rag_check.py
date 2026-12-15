"""Live integration check through the frontend proxy, using existing local models."""
import argparse
import json
from pathlib import Path
import time

import httpx


def run(base, title, levels):
    report = {"module": title, "levels": {}}
    with httpx.Client(trust_env=False, timeout=15) as client:
        target = None
        for doc in client.get(base + "/api/documents").raise_for_status().json():
            root = base + "/api/documents/" + doc["id"]
            for module in client.get(root + "/modules").raise_for_status().json():
                if module["title"] == title:
                    target = root + "/modules/" + module["id"]
                    break
            if target:
                break
        if not target:
            raise RuntimeError("Requested module was not found in the local library.")
        for level in levels:
            started = time.monotonic()
            path = target + "/web/" + level
            response = client.post(path + "?regenerate=true").raise_for_status().json()
            if response.get("status") == "busy":
                report["levels"][level] = dict(valid_citations=False, relevant_to_find_performance=False, result=response)
                continue
            previous = None
            network_failures = 0
            while time.monotonic() - started < 160:
                try:
                    response = client.get(path).raise_for_status().json()
                    network_failures = 0
                except (httpx.RequestError, httpx.HTTPStatusError):
                    network_failures += 1
                    if network_failures > 3:
                        raise
                    time.sleep(1)
                    continue
                status = response.get("status")
                if status != previous:
                    print(level, status, round(time.monotonic() - started, 2), "seconds", flush=True)
                    previous = status
                if status in ("ready", "partial", "error", "busy"):
                    break
                time.sleep(.75)
            valid = status in ("ready", "partial") and bool(response.get("sources")) and bool(response.get("sections"))
            by_id = {s["id"]: s for s in response.get("sources", [])}
            for section in response.get("sections", []):
                valid = valid and bool(section.get("citations"))
                for citation in section.get("citations", []):
                    source = by_id.get(citation["source_id"], {})
                    normalize = lambda value: " ".join(value.split()).casefold()
                    valid = valid and len(citation["quote"].strip()) >= 12 and normalize(citation["quote"]) in normalize(source.get("text", ""))
            source_text = " ".join(s["text"] for s in by_id.values()).lower()
            relevant = "compression" in source_text and any(term in source_text for term in ("amortiz", "ackermann", "o(n)", "complexity"))
            report["levels"][level] = dict(valid_citations=bool(valid), relevant_to_find_performance=relevant,
                client_seconds=round(time.monotonic() - started, 3), result=response)
            print(level, "validated", bool(valid), "relevant", relevant, "timings", response.get("timings"), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:5173")
    parser.add_argument("--module", default="Performance of Find Algorithm")
    parser.add_argument("--levels", nargs="+", default=["easy", "intermediate", "expert"])
    parser.add_argument("--output", default="evaluation/web_rag_latest.json")
    args = parser.parse_args()
    report = run(args.base, args.module, args.levels)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    raise SystemExit(0 if all(row["valid_citations"] and row["relevant_to_find_performance"] for row in report["levels"].values()) else 1)
