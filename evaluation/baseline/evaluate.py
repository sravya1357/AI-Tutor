"""Manual evidence labels for DAA - Unit 1.pdf. No external services."""
import argparse
from pathlib import Path
from statistics import mean

import main
import pipeline as rag
import generation as gen

CASES = [
    ("What character must an identifier begin with?", {13: "begins with a letter"}),
    ("How does break affect a loop?", {16: "exit of the loop"}),
    ("What distinguishes direct and indirect recursion?", {22: "indirect recursive"}),
    ("What result do the GCD and RGCD traces give for 4 and 6?", {27: "return 2", 28: "return 2"}),
    ("How many golden disks were stacked in the Towers of Hanoi puzzle?", {29: "64 golden disks"}),
    ("Which two parts make up the memory needed by a program?", {39: "fixed part", 40: "fixed space requirement"}),
    ("Which two methods determine the step count of a program?", {49: "tabular"}),
    ("What is the runtime of binary search?", {71: "binary search"}),
]


def evaluate(path, k, live):
    chunks = main.read(path / "chunks.json")
    index = main.read(path / "keywords.json")
    collection = main.db().get_collection(path.name, embedding_function=None)
    scores = {name: [] for name in ("semantic", "keyword", "hybrid")}
    for question, labels in CASES:
        gold = {c["id"] for c in chunks if c["page"] in labels
                and labels[c["page"]] in " ".join(c["text"].lower().split())}
        if {c["page"] for c in chunks if c["id"] in gold} != set(labels):
            raise ValueError("Evidence label missing. Check the PDF edition and chunking.")
        print(question, flush=True)
        cache = {}
        for name, hits in rag.rankings(collection, chunks, index, question, rag.encoder(), k).items():
            ids = [c["id"] for c in hits]
            relevant = gold.intersection(ids)
            rr = next((1/r for r, key in enumerate(ids, 1) if key in gold), 0)
            row = [len(relevant)/k, len(relevant)/len(gold), rr]
            print(" ", name, [c["page"] for c in hits], end=" ", flush=True)
            if live:
                context = rag.context(chunks, hits)
                key = tuple(c["id"] for c in context)
                if key not in cache:
                    try:
                        cache[key] = gen.answer(question, context)
                    except gen.GenerationError as exc:
                        cache[key] = {"answer": f"Generation failed: {exc}", "sources": []}
                answer = cache[key]
                cited = answer["sources"]
                correct = sum(c["id"] in gold for c in cited)
                row.extend([correct/len(cited) if cited else 0, int(bool(cited))])
                print(answer["answer"], "cited pages", [c["page"] for c in cited], end="")
            scores[name].append(row)
            print(flush=True)
    print(f"Mode P@{k} R@{k} MRR@{k}", "CitationAccuracy Coverage" if live else "")
    for name, rows in scores.items():
        print(name, *(round(mean(col), 4) for col in zip(*rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("document_id", type=main.UUID)
    parser.add_argument("--live", action="store_true", help="Include Qwen citation evaluation")
    parser.add_argument("--k", type=int, choices=range(1,11), default=2)
    args = parser.parse_args()
    evaluate(main.folder(args.document_id), args.k, args.live)
