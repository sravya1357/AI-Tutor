"""Adaptive lessons built from stable module topics and their original PDF chunks."""
from itertools import groupby
import re

import generation as gen

LEVELS = ("easy", "intermediate", "expert")
REVISION = 5
FORMATS = {
    "easy": (gen.EasyLessonPart, "key_idea", "Key idea", "Read the example once and describe what changes in your own words."),
    "intermediate": (gen.IntermediateLessonPart, "worked_detail", "Method or worked detail", "Trace the input, intermediate steps and result on the original page."),
    "expert": (gen.ExpertLessonPart, "technical_analysis", "Technical analysis", "Which assumptions or edge cases would you need to check beyond the example?"),
}
PROMPTS = {
    "easy": (
        "Define one idea in plain language in key_idea. In explanation, teach that idea in "
        "clear steps. Use enough detail for a beginner to understand the complete idea. "
        "Include at most one short everyday analogy. Avoid a list of every technical term.", 200,
        "basic definition purpose simple steps introduction",
    ),
    "intermediate": (
        "Explain how the method works using the PDF's technical terms. Put a specific source example, "
        "formula or algorithm step in worked_detail and explain its inputs and result. "
        "Include every necessary step and condition without repeating the explanation. Add an example when useful. "
        "If the PDF omits a worked detail, identify that gap.", 360,
        "working principle technical definition algorithm formula worked example",
    ),
    "expert": (
        "Cover the distinct mechanisms, formulas and implementation details actually given in "
        "each supplied section. In technical_analysis, discuss an assumption, derivation, "
        "complexity claim, trade-off or edge case supported by the excerpts, or name a specific "
        "question the evidence leaves open. Add at most one short analytical practice question in supplements. "
        "Use depth proportional to the available evidence and retain all necessary technical conditions. "
        "Avoid a basic glossary.", 600, "",
    ),
}


def task_for(level, title, expanded=True):
    if not expanded:
        focus = {
            "easy": "Give a plain definition in key_idea. Explain the mechanism and necessary steps in beginner-friendly language; add an illustrative analogy when helpful.",
            "intermediate": "Explain the mechanism and key result, including any stated complexity bound and required conditions. In worked_detail, give the necessary PDF-backed steps or worked example without repeating explanation.",
            "expert": "Explain the PDF-stated mechanisms, mathematical results, assumptions and necessary derivation steps. In technical_analysis, cover supported limitations, trade-offs and edge cases. Identify PDF evidence gaps without claiming that no proof exists.",
        }[level]
        return (f"Write a {level} lesson section for {title[:180]!r}. {focus} "
                "Be concise by removing repetition, not necessary information. Completeness takes priority over brevity. "
                "Retain essential definitions, steps, formulas, conditions and citations in this first explanation. "
                "Do not defer essential information to More detail. Use only PDF facts; state evidence gaps. "
                "Put generated illustrations in supplements when they clarify the concept. "
                "Label any analogy as illustrative. Cite supporting chunk_ids. /no_think")
    return (
        f"Write a {level} lesson section for {title[:180]!r}. {PROMPTS[level][0]} "
        "Use only PDF-supported facts in the teaching fields. Cite relevant chunk_ids. "
        "Put original illustrations and questions only in supplements. Avoid repeating the same point "
        "across fields. State gaps explicitly and write directly to the learner. /no_think"
    )


def preserve_bound_conditions(text, chunks):
    """Keep an explicitly stated amortized bound and both of its conditions.

    Small models can turn a sequence bound into a single-operation bound when
    shortening prose. Copy the exact cited PDF sentence instead of regenerating
    it or inferring a new mathematical result.
    """
    notation = r"ackermann|\balpha\s*\(|α\s*\("
    if not re.search(notation, text, re.I):
        return text
    for chunk in chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            if (re.search(notation, sentence, re.I) and re.search(r"amortiz|amortis", sentence, re.I)
                    and re.search(r"union by (?:rank|size)", sentence, re.I)
                    and re.search(r"path compression", sentence, re.I)):
                sentences = re.split(r"(?<=[.!?])\s+", text)
                corrected = []
                inserted = False
                for item in sentences:
                    if re.search(notation, item, re.I):
                        if not inserted:
                            corrected.append(sentence.strip())
                            inserted = True
                    else:
                        corrected.append(item)
                return " ".join(corrected)
    return text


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


def split_for_recovery(part):
    """Split an oversized teaching section without discarding source material."""
    depth = part.get("recovery_depth", 0)
    chunks = part["chunks"]
    if depth >= 2:
        return []
    if len(chunks) > 1:
        midpoint = len(chunks)//2
        groups = [chunks[:midpoint], chunks[midpoint:]]
    elif chunks and len(chunks[0]["text"]) >= 300:
        text = chunks[0]["text"]
        midpoint = len(text)//2
        boundaries = [m.end() for m in re.finditer(r"[.!?]\s+|\n\s*\n", text)
                      if len(text)//4 <= m.end() <= 3*len(text)//4]
        boundary = min(boundaries, key=lambda position: abs(position-midpoint)) if boundaries else text.rfind(" ", 0, midpoint)
        if boundary <= 0:
            return []
        groups = [[dict(chunks[0], text=text[:boundary].rstrip())],
                  [dict(chunks[0], text=text[boundary:].lstrip())]]
    else:
        return []
    return [dict(part, chunks=group, recovery_depth=depth+1) for group in groups]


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
    limit = gen.mode_budget(level)
    context = min(4096, gen.model_context())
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
        # Topics already carry their source passages. Rank those locally instead
        # of embedding and searching the entire module once per topic.
        ranked = list(rows)
        if level == "intermediate":
            ranked.sort(key=technical_markers, reverse=True)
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


def render_part(part, level, on_progress=None):
    chunks = part["chunks"]
    schema, field, label, activity = FORMATS[level]
    limit = gen.mode_budget(level)
    task = task_for(level, part["heading"], expanded=part.get("expanded", True))
    if part.get("resume_from_limit"):
        task += (" The heading may be an imperfect figure caption. Teach the subject actually described "
                 "by the excerpts. Keep necessary facts, avoid repeating them across fields, and add "
                 "only illustrations that help explain those facts.")
    # Slides with few explanatory words cannot support a long technical treatment.
    explanatory_words = sum(len(re.findall(r"[^\W\d_]{3,}", chunk["text"])) for chunk in chunks)
    if explanatory_words < 35:
        task += (
            " The extract is sparse. Keep detail proportional to its evidence. Describe only what "
            "the extract demonstrates. Omit formulas, runtimes, and other claims absent from it. "
            "Leave supplements empty when the extract does not support them."
        )
    source_activity = all(visual_source(chunk) for chunk in chunks)
    source_fallback = False
    if source_activity:
        reply = schema(
            explanation="Use the original PDF page to inspect this visual source.",
            chunk_ids=[chunk["id"] for chunk in chunks], supplements=[], **{field: activity},
        )
    else:
        options = dict(max_output=limit, require_full_context=True,
                       context_limit=min(4096, gen.model_context()),
                       num_threads=gen.cpu_threads())
        if part.get("automatic_section_recovery") and split_for_recovery(part):
            options["split_on_limit"] = True
        if on_progress is not None:
            options["on_progress"] = on_progress
        if part.get("resume_from_limit"):
            options["resume_from_limit"] = True
        try:
            reply = gen.generate(schema, task, chunks, **options)
        except gen.GenerationError as exc:
            exhausted_leaf = exc.code == "output_limit" and not split_for_recovery(part)
            if exc.code != "repetitive_output" and not exhausted_leaf:
                raise
            # Preserve all supplied PDF information instead of accepting a
            # repetitive model draft or spending another call on the same loop.
            reply = schema(explanation="\n\n".join(chunk["text"].strip() for chunk in chunks),
                           chunk_ids=[chunk["id"] for chunk in chunks], supplements=[], **{field: "PDF explanation"})
            source_fallback = True
    available = {c["id"] for c in chunks}
    if not reply.chunk_ids or not set(reply.chunk_ids) <= available:
        raise gen.GenerationError("The lesson returned an invalid PDF citation.")
    if not source_fallback and not part.get("expanded", True):
        cited = [c for c in chunks if c["id"] in reply.chunk_ids]
        reply.explanation = preserve_bound_conditions(reply.explanation, cited)
        setattr(reply, field, preserve_bound_conditions(getattr(reply, field), cited))
    supplements = [
        {"kind": item.kind, "text": gen.clean_answer(item.text)} for item in reply.supplements
    ]
    explanation = reply.explanation.strip() if source_fallback else gen.clean_answer(reply.explanation)
    # Local models sometimes mirror a supplement in both fields. Keep it in its labelled field.
    for item in supplements:
        explanation = re.sub(re.escape(item["text"]), "", explanation, flags=re.I)
    explanation = re.sub(
        r"(?im)^\s*(?:\*\*)?(?:generated |illustrative )?"
        r"(?:analogy|example|supplementary explanation|practice question)"
        r"(?:\*\*)?[ \t]*:?[ \t]*(?:\*\*)?[ \t]*$",
        "", explanation,
    ) if not source_fallback else explanation
    explanation = explanation.strip() if source_fallback else gen.clean_answer(explanation)
    return {
        "topic_index": part["topic_index"],
        "heading": part["heading"],
        "source_headings": part.get("source_headings", []),
        "explanation": explanation,
        "focus_label": "Study activity" if source_activity else label,
        "focus_text": "" if source_fallback else gen.clean_answer(getattr(reply, field)),
        "source_fallback": source_fallback,
        "source_activity": source_activity,
        "supplements": supplements,
        "sources": [
            {key: chunk[key] for key in ("id", "page", "heading", "text")}
            for chunk in chunks if chunk["id"] in reply.chunk_ids
        ],
        "processed_chunk_ids": [chunk["id"] for chunk in chunks],
        "processed_pages": sorted({chunk["page"] for chunk in chunks}),
    }
