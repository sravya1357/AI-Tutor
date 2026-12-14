"""Adaptive lessons built from stable module topics and their original PDF chunks."""
from itertools import groupby
import re

import generation as gen

LEVELS = ("easy", "intermediate", "expert")
REVISION = 3
FORMATS = {
    "easy": (gen.EasyLessonPart, "key_idea", "Key idea", "Read the example once and describe what changes in your own words."),
    "intermediate": (gen.IntermediateLessonPart, "worked_detail", "Method or worked detail", "Trace the input, intermediate steps and result on the original page."),
    "expert": (gen.ExpertLessonPart, "technical_analysis", "Technical analysis", "Which assumptions or edge cases would you need to check beyond the example?"),
}
PROMPTS = {
    "easy": (
        "Define one idea in plain language in key_idea. In explanation, teach that idea in "
        "two short steps, using at most 55 words across both fields. Add one brief everyday "
        "analogy in supplements if it helps a beginner. Avoid a list of every technical term.", 250,
        "basic definition purpose simple steps introduction",
    ),
    "intermediate": (
        "Explain how the method works using the PDF's technical terms. Put a specific source example, "
        "formula or algorithm step in worked_detail and explain its inputs and result. "
        "Use about 110 words across both fields. If the PDF omits a worked detail, identify that gap.", 440,
        "working principle technical definition algorithm formula worked example",
    ),
    "expert": (
        "Cover the distinct mechanisms, formulas and implementation details actually given in "
        "each supplied section. In technical_analysis, discuss an assumption, derivation, "
        "complexity claim, trade-off or edge case supported by the excerpts, or name a specific "
        "question the evidence leaves open. Add one analytical practice question in supplements. "
        "Use depth proportional to the available evidence. Avoid a basic glossary.", 760, "",
    ),
}


def task_for(level, title):
    return (
        f"Write a {level} lesson section for {title[:180]!r}. {PROMPTS[level][0]} "
        "Use only PDF-supported facts in the teaching fields. Cite relevant chunk_ids. "
        "Put original illustrations and questions only in supplements. Avoid repeating the same point "
        "across fields. State gaps explicitly and write directly to the learner. /no_think"
    )


def batches(rows, max_chars, max_chunks):
    """Keep inputs bounded while preserving every Expert source in document order."""
    batch, size = [], 0
    for row in bounded_passages(rows, max_chars):
        cost = len(row["text"]) + len(row["id"]) + 12
        repeated = any(previous["id"] == row["id"] for previous in batch)
        if batch and (size + cost > max_chars or len(batch) == max_chunks or repeated):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += cost
    if batch:
        yield batch


def bounded_passages(rows, max_chars):
    for row in rows:
        text = row["text"]
        limit = max_chars - len(row["id"]) - 12
        while len(text) > limit:
            boundary = text.rfind(" ", limit // 2, limit + 1)
            end = boundary if boundary > 0 else limit
            yield {**row, "text": text[:end]}
            text = text[end:].lstrip()
        if text:
            yield {**row, "text": text}


def expert_parts(topic_index, title, rows, context, limit):
    """Group nearby source sections in a bounded call while keeping complete coverage."""
    task = task_for("expert", title)
    budget = max(512, 2 * (context - min(limit, context // 3) - 640) - len(task))
    # Cap the number of passages and the number of characters to keep each call responsive.
    for batch in batches(rows, min(budget, 3000), 4):
        headings = list(dict.fromkeys(row["heading"] for row in batch))
        yield {"topic_index": topic_index, "heading": title, "source_headings": headings, "chunks": batch}


def source_previews(module, chunks):
    """Provide short, technical and section-oriented previews without a model call."""
    by_id = {c["id"]: c for c in chunks}
    previews = []
    for topic in module["topics"]:
        ids = topic.get("source_chunk_ids") or topic["chunk_ids"]
        rows = [by_id[key] for key in ids if key in by_id]
        if not rows:
            previews.append(None)
            continue
        passages = [c for c in rows if c["text"].strip() != c["heading"].strip()]
        first = passages[0] if passages else rows[0]
        technical = max(passages, key=technical_markers) if passages else first
        previews.append({
            "easy": excerpt(first, 280),
            "intermediate": excerpt(technical, 680),
            "expert": [{"heading": row["heading"], "page": row["page"]}
                       for row in {(c["heading"], c["page"]): c for c in rows}.values()],
        })
    return previews


def excerpt(row, limit):
    text = row["text"].strip()
    if text == row["heading"].strip():
        text = ""
    if len(text) > limit:
        text = text[:limit].rsplit(None, 1)[0] + "…"
    return {"text": text, "page": row["page"], "heading": row["heading"]}


def technical_markers(chunk):
    return len(re.findall(r"\b(?:algorithm|step|formula|iteration|complexity|return|input|output)\b|[=≤≥]",
                          chunk["text"], flags=re.I))


def visual_source(chunk):
    """Slides with a caption or a numeric trace have little prose to generate from."""
    text = chunk["text"].strip()
    heading = chunk["heading"].strip()
    body = text[len(heading):] if text.casefold().startswith(heading.casefold()) else text
    words = re.findall(r"[^\W\d_]{2,}", body)
    return not body.strip() or (
        len(words) <= 3 and len(re.findall(r"\d+", body)) >= 4
    )


def plan(module, chunks, level, retrieve):
    by_id = {c["id"]: c for c in chunks}
    result, assigned = [], set()
    _, limit, focus = PROMPTS[level]
    context = gen.model_context()
    for number, topic in enumerate(module["topics"]):
        ids = topic.get("source_chunk_ids") or topic["chunk_ids"]
        rows = [by_id[key] for key in dict.fromkeys(ids) if key in by_id and key not in assigned]
        assigned.update(c["id"] for c in rows)
        title = topic["title"]
        if not rows:
            continue
        if level == "expert":
            result.extend(expert_parts(number, title, rows, context, limit))
            continue
        k = 2 if level == "easy" else 4
        topic_ids = {c["id"] for c in rows}
        ranked = [c for c in retrieve((title + " " + focus)[:1000]) if c["id"] in topic_ids]
        ranked_ids = dict.fromkeys(c["id"] for c in ranked + rows)
        ranked = [by_id[key] for key in ranked_ids]
        # Prefer explanatory passages to standalone slide titles when both are available.
        ranked.sort(key=lambda c: c["text"].strip() == c["heading"].strip())
        task = task_for(level, title)
        budget = max(512, 2 * (context - min(limit, context // 3) - 640) - len(task))
        for batch in batches(ranked[:k], budget, k):
            result.append({"topic_index": number, "heading": title, "chunks": batch})
    # Legacy notes can predate source_chunk_ids. Expert still covers unassigned chunks.
    if level == "expert":
        remaining = [c for c in chunks if c["id"] not in assigned]
        for _, items in groupby(remaining, key=lambda chunk: chunk["section"]):
            group = list(items)
            heading = group[0]["heading"]
            result.extend(expert_parts(len(module["topics"]) - 1, heading, group, context, limit))
    return result


def render_part(part, level):
    chunks = part["chunks"]
    schema, field, label, activity = FORMATS[level]
    limit = PROMPTS[level][1]
    task = task_for(level, part["heading"])
    # Slides with few explanatory words cannot support a long technical treatment.
    explanatory_words = sum(len(re.findall(r"[^\W\d_]{3,}", chunk["text"])) for chunk in chunks)
    if explanatory_words < 35:
        task += (
            " The extract is sparse. Use at most 55 words in explanation. Describe only what "
            "the extract demonstrates. Omit formulas, runtimes, and other claims absent from it. "
            "Leave supplements empty when the extract does not support them."
        )
        limit = min(limit, 250)
    source_activity = all(visual_source(chunk) for chunk in chunks)
    if source_activity:
        reply = schema(
            explanation="Use the original PDF page to inspect this visual source.",
            chunk_ids=[chunk["id"] for chunk in chunks], supplements=[], **{field: activity},
        )
    else:
        reply = gen.generate(schema, task, chunks,
                             max_output=limit, require_full_context=True)
    available = {c["id"] for c in chunks}
    if not reply.chunk_ids or not set(reply.chunk_ids) <= available:
        raise gen.GenerationError("The lesson returned an invalid PDF citation.")
    supplements = [
        {"kind": item.kind, "text": gen.clean_answer(item.text)} for item in reply.supplements
    ]
    explanation = gen.clean_answer(reply.explanation)
    # Local models sometimes mirror a supplement in both fields. Keep it in its labelled field.
    for item in supplements:
        explanation = re.sub(re.escape(item["text"]), "", explanation, flags=re.I)
    explanation = re.sub(
        r"(?im)^\s*(?:\*\*)?(?:generated |illustrative )?"
        r"(?:analogy|example|supplementary explanation|practice question)"
        r"(?:\*\*)?[ \t]*:?[ \t]*(?:\*\*)?[ \t]*$",
        "", explanation,
    )
    explanation = gen.clean_answer(explanation)
    return {
        "topic_index": part["topic_index"],
        "heading": part["heading"],
        "source_headings": part.get("source_headings", []),
        "explanation": explanation,
        "focus_label": "Study activity" if source_activity else label,
        "focus_text": gen.clean_answer(getattr(reply, field)),
        "source_activity": source_activity,
        "supplements": supplements,
        "sources": [
            {key: chunk[key] for key in ("id", "page", "heading", "text")}
            for chunk in chunks if chunk["id"] in reply.chunk_ids
        ],
        "processed_chunk_ids": [chunk["id"] for chunk in chunks],
        "processed_pages": sorted({chunk["page"] for chunk in chunks}),
    }
