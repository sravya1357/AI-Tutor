import math
import json

import pytest

import pipeline as rag
from evaluation.metrics import gold_chunks, retrieval_metrics
from evaluation.reporting import csv_export
from test_app import LocalTestEncoder
import learning


def test_generated_analogy_is_displayed_only_as_a_supplement(monkeypatch):
    import generation as gen
    analogy = "Imagine sorting books by title."
    reply = gen.EasyLessonPart(
        key_idea="Putting things in order.",
        explanation="Sorting arranges items.\n\n**Analogy**: " + analogy,
        chunk_ids=["c1"], supplements=[dict(kind="analogy", text=analogy)],
    )
    monkeypatch.setattr(gen, "generate", lambda *args, **kwargs: reply)
    chunk = dict(id="c1", page=1, heading="Sorting", text="Sorting arranges items.")
    result = learning.render_part(dict(topic_index=0, heading="Sorting", chunks=[chunk]), "easy")
    assert result["explanation"] == "Sorting arranges items."
    assert result["supplements"] == [dict(kind="analogy", text=analogy)]


def test_sparse_expert_slide_keeps_mode_allowance_without_inventing_analysis(monkeypatch):
    import generation as gen

    def generate(schema, task, chunks, **options):
        assert options["max_output"] == gen.mode_budget("expert")
        assert "at most 55 words" not in task
        return schema(explanation="The example shows the values being sorted.",
                      technical_analysis="The slide gives no complexity derivation.",
                      chunk_ids=["c29"], supplements=[])

    monkeypatch.setattr(gen, "generate", generate)
    chunks = [dict(id="c29", page=20, heading="Selection Sort",
                   text="Selection Sort\nCompare the first two values and swap them.\n10\n5\n15\n12"),
              dict(id="c30", page=21, heading="Selection Sort Algorithm Tracing",
                   text="Selection Sort Algorithm Tracing")]
    part = learning.render_part(dict(topic_index=0, heading="Selection Sort", chunks=chunks), "expert")
    assert part["processed_pages"] == [20, 21]
    assert [source["page"] for source in part["sources"]] == [20]


def test_visual_module_has_distinct_activities_without_ollama(monkeypatch):
    import generation as gen

    def unavailable(*args, **kwargs):
        pytest.fail("Numeric traces and captions should not wait for Ollama.")

    monkeypatch.setattr(gen, "generate", unavailable)
    chunks = [dict(id="c29", page=20, heading="Selection Sort",
                   text="Selection Sort\n10\n5\n15\n12\n5\n10\n12\n15"),
              dict(id="c30", page=21, heading="Selection Sort Algorithm Tracing",
                   text="Selection Sort Algorithm Tracing")]
    part = dict(topic_index=0, heading="Selection Sort", chunks=chunks)
    results = [learning.render_part(part, level) for level in learning.LEVELS]
    assert len({r["focus_text"] for r in results}) == 3
    assert all(r["source_activity"] and [c["page"] for c in r["sources"]] == [20, 21] for r in results)


def test_learning_previews_select_intro_technical_detail_and_source_outline():
    chunks = [
        dict(id="c1", page=1, heading="Introducing sorting", text="Sorting puts items in order."),
        dict(id="c2", page=2, heading="Algorithm analysis",
             text="Algorithm input and output. Iteration step. Complexity formula: T(n) = n."),
    ]
    module = {"topics": [{"source_chunk_ids": ["c1", "c2"]}]}
    preview, = learning.source_previews(module, chunks)
    assert preview["easy"]["page"] == 1
    assert preview["intermediate"]["page"] == 2
    assert "formula" in preview["intermediate"]["text"]
    assert [item["page"] for item in preview["expert"]] == [1, 2]


def test_metric_denominators_and_rank_discount():
    result = retrieval_metrics(["irrelevant","b","a"],{"a":2,"b":2},3)
    assert result["precision"] == pytest.approx(2/3)
    assert result["recall"] == 1
    assert result["hit_rate"] == 1
    assert result["mrr"] == .5
    assert result["ndcg"] == pytest.approx((3/math.log2(3)+3/2)/(3+3/math.log2(3)))
    assert retrieval_metrics([],{"a":2},3)["recall"] == 0
    assert retrieval_metrics(["a","a"],{"a":2},3)["precision"] == pytest.approx(1/3)


def test_gold_anchors_ignore_chunk_ids():
    case = {"evidence":[dict(page=5,quote="the ground truth")]}
    gold, missing = gold_chunks(case,[dict(id="new-id",page=5,text="THE\nGROUND truth is here.")])
    assert gold == {"new-id":2} and not missing


def test_metadata_filter_applies_to_keyword_and_semantic():
    chunks = [dict(id=f"c{i}",page=i+1,section=i,module_id=f"m{i}",heading="Networks",
                   module_title="Networks",text="TCP/IP networking "+str(i)) for i in range(3)]
    class Collection:
        def query(self,**kwargs):
            assert kwargs["where"] == {"page":2}
            assert kwargs["include"] == ["distances"]
            return dict(ids=[["c1"]],distances=[[.1]])
    results = rag.rankings(Collection(),chunks,rag.keyword_index(chunks),"networks",
                           LocalTestEncoder(),3,where={"page":2})
    assert all([r["id"] for r in hits]==["c1"] for hits in results.values())


def test_weighted_fusion_and_near_duplicates():
    text = "TCP/IP networking routes packets across many interconnected systems using common protocols and destination addresses"
    chunks = [dict(id="a",page=1,heading="Network",module_title="Networks",text=text),
              dict(id="b",page=1,heading="Network",module_title="Networks",text=text+"."),
              dict(id="c",page=2,heading="Network",module_title="Networks",text="TCP/IP links networks")]
    class Collection:
        def query(self,**kwargs):
            return dict(ids=[["c","a","b"]],distances=[[.01,.2,.21]])
    for fusion in ("rrf","weighted_rrf","score"):
        hits = rag.rankings(Collection(),chunks,rag.keyword_index(chunks),"TCP/IP",
                            LocalTestEncoder(),5,"hybrid",fusion=fusion,semantic_weight=.75)["hybrid"]
        assert len({r["id"] for r in hits} & {"a","b"}) == 1
        assert "c" in {r["id"] for r in hits}


def test_json_and_csv_reports_are_local_and_exportable(tmp_path,monkeypatch):
    import evaluation.reporting as reports
    monkeypatch.setattr(reports,"ROOT",tmp_path)
    target = tmp_path/"reports"/"doc"
    target.mkdir(parents=True)
    (target/"answers_baseline.json").write_text(json.dumps({"rows":[
        dict(case_id="q1",question="=FORMULA()",answer="text")]}))
    exported = csv_export("doc")
    assert "'=FORMULA()" in exported
    assert "Not measured" not in exported  # unknown numeric values remain empty, not zero


@pytest.mark.skipif(not __import__("os").getenv("REAL_MODEL"),reason="Use cached MiniLM for token-window checks")
def test_overlap_and_embedding_cache_are_bounded():
    model = rag.encoder()
    text = "Network protocols carry data reliably between computers. " * 130
    parts = list(rag.token_windows(text,model,192,24))
    assert len(parts)>1
    assert all(len(model.tokenizer.encode(p).ids)<=192 for p in parts)
    assert all(p.strip() for p in parts)
    vectors = model.embed_documents([parts[0],parts[0]])
    assert vectors[0] == vectors[1]
@pytest.mark.parametrize("level", ["easy", "intermediate"])
def test_lesson_planning_uses_assigned_sources_without_search(level):
    chunks = [
        dict(id="title", heading="Sorting", text="Sorting", page=1),
        dict(id="prose", heading="Introduction", text="Sorting arranges a sequence of values.", page=2),
        dict(id="method", heading="Algorithm", text="Algorithm steps: compare a[i] > a[j], then swap.", page=3),
    ]
    module = {"topics": [{"title": "Sorting", "source_chunk_ids": [c["id"] for c in chunks]}]}

    def search_should_not_run(_question):
        pytest.fail("Assigned topic sources should not require another search.")

    parts = learning.plan(module, chunks, level, search_should_not_run)
    assert parts
    selected = [c for part in parts for c in part["chunks"]]
    assert selected[0]["id"] != "title"
    assert {c["id"] for c in selected} <= {c["id"] for c in chunks}
    if level == "intermediate":
        assert selected[0]["id"] == "method"


def test_expert_plan_covers_all_sections_with_bounded_batches(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    chunks = [dict(id=f"c{i}", section=i // 3, heading=f"Section {i // 3}",
                   text="Independent technical passage. " * 60, page=i+1)
              for i in range(21)]
    module = {"topics": [
        {"title": "First", "source_chunk_ids": [c["id"] for c in chunks[:9]]},
        {"title": "Second", "source_chunk_ids": [c["id"] for c in chunks[9:]]},
    ]}
    def retrieval_is_not_needed(_question):
        pytest.fail("Expert should walk the source sections without top-K retrieval.")
    parts = learning.plan(module, chunks, "expert", retrieval_is_not_needed)
    assert {c["id"] for part in parts for c in part["chunks"]} == {c["id"] for c in chunks}
    assert {part["topic_index"] for part in parts} == {0, 1}
    for part in parts:
        ragged = part["chunks"]
        assert [c["section"] for c in ragged] == sorted(c["section"] for c in ragged)
        assert len({c["id"] for c in ragged}) == len(ragged)
        import generation as gen
        gen.request_payload(gen.LessonPart, learning.task_for("expert", part["heading"]),
                            ragged, max_output=950, require_full_context=True)

