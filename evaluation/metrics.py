"""Reference-based metrics with explicit denominators and no external services."""
import math
from statistics import mean


def normalized(text):
    return " ".join(text.casefold().split())


def gold_chunks(case, chunks):
    gold = {}
    missing = []
    for ref in case["evidence"]:
        matches = [c["id"] for c in chunks if c["page"] == ref["page"]
                   and normalized(ref["quote"]) in normalized(c["text"])]
        if not matches:
            missing.append(ref)
        for key in matches:
            gold[key] = 2
    return gold, missing


def retrieval_metrics(ids, gold, k):
    ids = list(dict.fromkeys(ids))[:k]
    relevant = [int(key in gold) for key in ids]
    dcg = sum((2 ** gold.get(key, 0) - 1) / math.log2(i + 2) for i, key in enumerate(ids))
    ideal = sum((2 ** grade - 1) / math.log2(i + 2)
                for i, grade in enumerate(sorted(gold.values(), reverse=True)[:k]))
    return {
        "precision": sum(relevant) / k,
        "recall": sum(relevant) / len(gold) if gold else 0,
        "hit_rate": float(any(relevant)),
        "mrr": next((1 / (i + 1) for i, value in enumerate(relevant) if value), 0),
        "ndcg": dcg / ideal if ideal else 0,
    }


def aggregate(rows):
    return {key: mean(row[key] for row in rows)
            for key in ("precision", "recall", "hit_rate", "mrr", "ndcg")} if rows else {}
