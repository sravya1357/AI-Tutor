"""Measure prompt reuse without shortening the answer or spending search credits.

Run: .venv/bin/python -m evaluation.prefix_latency_check --rounds 1
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generation as gen


EVIDENCE = [
    dict(id="c1", text="Disjoint Set Union represents each set as a rooted tree. Find follows parent pointers until it reaches the representative root. An unbalanced tree can become a chain, so an unoptimized Find can take linear time."),
    dict(id="c2", text="Path compression updates visited nodes to point directly to the representative root. This shortens paths for later queries. The representative and membership of the sets remain the same; only parent pointers along the search path change."),
    dict(id="c3", text="Union by rank attaches the lower-rank root below the higher-rank root. Together with path compression, it gives amortized inverse Ackermann cost per operation. An amortized bound concerns a sequence of operations, not every individual call."),
    dict(id="c4", text="A single Find may still visit several parent edges. Distinguish its individual traversal cost from the amortized bound across a sequence. Claims about performance must retain both balancing and compression conditions; compression alone does not establish the combined bound."),
]
ANSWER = (
    "Find follows parent pointers to the representative root. Path compression points visited nodes "
    "directly to that root. Together with union by rank, it gives amortized inverse Ackermann cost "
    "per operation. This bound concerns a sequence; a single Find can still visit multiple edges."
)


def run(rounds):
    report = dict(
        methodology="Identical complete answer text and supporting IDs, identical evidence, model, 4096 context, CPU threads and 350-token allowance. Uses the production streaming payload preparation. Task-first restores only the earlier instruction ordering. The first mode warms each layout; compare subsequent modes. JSON whitespace can vary, so output token counts are recorded. No Tavily or extraction calls. This isolates prompt processing, not a whole-module speed guarantee.",
        configuration=gen.configuration("easy"), answer_sha256=hashlib.sha256(ANSWER.encode()).hexdigest(),
        evidence_sha256=hashlib.sha256(json.dumps(EVIDENCE, sort_keys=True).encode()).hexdigest(), runs=[],
    )
    for round_number in range(rounds):
        layouts = ("task_first", "evidence_first") if round_number % 2 == 0 else ("evidence_first", "task_first")
        for layout in layouts:
            for mode in ("easy", "intermediate", "expert"):
                task = f"Teach {mode} Find: explain the complete mechanism, necessary conditions and individual-call limitation from the evidence."
                base, timeout = gen.request_payload(gen.Answer, task, EVIDENCE, max_output=350,
                                                    require_full_context=True, context_limit=4096, num_threads=gen.cpu_threads())
                payload = gen.streaming_payload(base)
                if layout == "task_first":
                    payload["messages"][1]["content"] = base["messages"][1]["content"]
                # Hold answer content constant so shortened output cannot explain a gain.
                payload["format"]["properties"]["answer"] = dict(type="string", const=ANSWER)
                payload["format"]["properties"]["chunk_ids"] = dict(type="array", const=[c["id"] for c in EVIDENCE])
                started, first_token, raw, final = time.perf_counter(), None, "", None
                with httpx.stream("POST", gen.OLLAMA_CHAT, json=payload, trust_env=False,
                                  timeout=httpx.Timeout(timeout, connect=5)) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        if event.get("error"):
                            raise RuntimeError("Ollama rejected the benchmark request.")
                        content = event.get("message", {}).get("content", "")
                        if content and first_token is None:
                            first_token = time.perf_counter()-started
                        raw += content
                        if event.get("done"):
                            final = event
                            break
                if final is None:
                    raise RuntimeError("Ollama interrupted the benchmark response.")
                result = gen.Answer.model_validate_json(raw)
                if result.answer != ANSWER or result.chunk_ids != [c["id"] for c in EVIDENCE]:
                    raise RuntimeError("Benchmark answer or citations changed; timings are not comparable.")
                row = dict(round=round_number+1, layout=layout, mode=mode, exact_same_answer=True,
                           total_seconds=round(time.perf_counter()-started, 4),
                           first_token_seconds=round(first_token, 4) if first_token is not None else None,
                           prompt_seconds=round(final.get("prompt_eval_duration", 0)/1e9, 4),
                           eval_seconds=round(final.get("eval_duration", 0)/1e9, 4),
                           prompt_tokens=final.get("prompt_eval_count"), output_tokens=final.get("eval_count"))
                report["runs"].append(row)
                print(json.dumps(row), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, default=ROOT/"evaluation"/"prefix_latency_latest.json")
    args = parser.parse_args()
    load_dotenv(ROOT/".env")
    result = run(args.rounds)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
