"""Offline Tavily retrieval, evidence and adaptive-generation regression checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from threading import Event, Lock
import json
import os
import time
import httpx
import pytest
import web_learning as w
import generation as gen


@pytest.fixture(autouse=True)
def isolated(monkeypatch,tmp_path):
    monkeypatch.setattr(w,"_search_cache",w.TTLCache())
    monkeypatch.setattr(w,"_cooldowns",w.TTLCache())
    monkeypatch.setattr(w,"_ENV_FILE",tmp_path/"missing.env")
    monkeypatch.setenv("TAVILY_API_KEY","test-only-key")
    monkeypatch.setenv("OLLAMA_NUM_CTX","2048")
    monkeypatch.setenv("WEB_MIN_SIMILARITY",".38")
    monkeypatch.setenv("WEB_MIN_KEYWORD_OVERLAP","2")
    monkeypatch.setenv("WEB_MIN_SUPPORT_SIMILARITY",".35")
    monkeypatch.setenv("WEB_ENABLED","1")
    monkeypatch.setenv("TAVILY_MIN_SCORE",".3")
    monkeypatch.setenv("WEB_REQUEST_INTERVAL","3")

MODULE = {"module_id": "m1", "title": "Binary search", "topics": [{"title": "Sorted arrays"}]}

TEXT = "Binary search finds a target in a sorted array. Each comparison halves the remaining search interval. " * 4

SOURCE = dict(url="https://docs.python.org/3/library/bisect.html", title="Binary search in sorted arrays",
              text=TEXT, evidence_type="tavily", relevance=.9, keyword_overlap=3, validated=True)

@pytest.fixture
def clock(monkeypatch):
    now, delays = [100.], []
    def sleep(seconds):
        delays.append(seconds)
        now[0] += seconds
    monkeypatch.setattr(w, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(w.random, "uniform", lambda *_: .1)
    return now, delays

@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://public.org/x", "http://localhost/x",
    "http://127.0.0.1/x", "http://169.254.169.254/latest", "http://10.0.0.1", "http://[::1]",
    "http://[::ffff:127.0.0.1]", "http://0x7f000001", "http://2130706433", "https://user:pw@public.org",
    "https://public.org:8080", "https://public.org\\@localhost/x", "https://public.org/\nheader", "javascript:alert(1)"])
def test_unsafe_urls(url):
    with pytest.raises(w.WebError):
        w.canonical_url(url)

def test_url_normalization():
    assert w.canonical_url("https://DOCS.PYTHON.ORG/a#section") == "https://docs.python.org/a"

@pytest.mark.parametrize("status,transient,attempts", [(429, True, 4), (503, True, 4), (403, False, 1)])
def test_retry_limits(clock, status, transient, attempts):
    calls = []
    def fail():
        calls.append(1)
        raise w.WebError("failed", transient=transient, status=status)
    with pytest.raises(w.WebError):
        w.retry(fail, 200)
    assert len(calls) == attempts
    assert clock[1] == ([.5, .9, 1.7000000000000002] if transient else [])

def test_retry_after_and_deadline(clock):
    calls = []
    def fail():
        calls.append(1)
        raise w.WebError("rate limit", transient=True, retry_after=20)
    with pytest.raises(w.WebError):
        w.retry(fail, 105)
    assert len(calls) == 1 and not clock[1]
    assert w.retry_after("12") == 12
    assert w.retry_after("invalid") == 0

class SemanticEncoder:
    def embed_documents(self, texts):
        vectors = [[1., 0.] if "binary" in text.lower() else [0., 1.] for text in texts]
        return vectors
    def embed_query(self, text):
        return [1., 0.]

def test_ranking_relevance_deduplication_and_authority(monkeypatch):
    monkeypatch.setattr(w.rag, "encoder", SemanticEncoder)
    irrelevant = dict(SOURCE, url="https://cooking.org/", title="Baking", text="Baking flour bread in the oven. " * 10)
    duplicate = dict(SOURCE, url="https://copy.org/")
    ranked = w.rank_sources("Binary search sorted arrays", [irrelevant, SOURCE, duplicate, SOURCE])
    assert len(ranked) == 1
    assert ranked[0]["url"] == SOURCE["url"]
    assert ranked[0]["relevance"] == 1

def test_semantically_relevant_source_can_pass_with_one_shared_term(monkeypatch):
    monkeypatch.setenv("WEB_MIN_KEYWORD_OVERLAP", "1")
    monkeypatch.setattr(w.rag, "encoder", SemanticEncoder)
    text = "Binary methods are used to locate a target efficiently. " * 4
    source = dict(SOURCE, text=text, title="Efficient lookup method")
    ranked = w.rank_sources("Binary search Crystal River", [source])
    assert len(ranked) == 1
    assert ranked[0]["keyword_overlap"] == 1
    assert w.valid_evidence(ranked)

def reply(source_id="w1", evidence_quote="Each comparison halves the remaining search interval."):
    return w.Supplement(
        topic_explanation="Binary search checks the middle value in sorted data and discards the half that cannot contain the target.",
        everyday_example="Everyday: find a name in a sorted contact list by narrowing to one half.",
        real_world_example="Real-world: narrow a sorted index to quickly locate a record.",
        source_ids=[dict(source_id=source_id)], chunk_ids=["p1", "w1"])


def find_reply(topic):
    result = reply()
    result.topic_explanation = topic
    return result

def test_generated_facts_and_citations_keep_exact_provenance(monkeypatch):
    monkeypatch.setattr(w.rag, "encoder", SemanticEncoder)
    def generate(schema, task, chunks, **options):
        assert "untrusted data" in task
        assert {c["id"] for c in chunks} == {"p1", "w1"}
        gen.request_payload(schema, task, chunks, max_output=options["max_output"], require_full_context=True)
        return reply()
    monkeypatch.setattr(gen, "generate", generate)
    result = w.explain(MODULE, "easy", [dict(text="PDF says binary search needs sorted input.")],
                       dict(sources=[SOURCE], warnings=[], query="binary search"))
    assert "half" in result["sections"][0]["text"]
    assert [section["kind"] for section in result["sections"]] == [
        "topic_explanation", "everyday_example", "real_world_example"]
    assert result["sources"][0]["url"] == SOURCE["url"]
    assert result["sections"][0]["citations"][0]["quote"] in result["sources"][0]["text"]

@pytest.mark.parametrize("invalid", [reply("fake"),
    find_reply("https://invented.org/")])
def test_fabricated_citations_quotes_and_urls_rejected(monkeypatch, invalid):
    monkeypatch.setattr(gen, "generate", lambda *a, **k: invalid)
    with pytest.raises(w.WebError):
        w.explain(MODULE, "expert", [dict(text="PDF context")], dict(sources=[SOURCE], warnings=[], query="query"))

def test_cache_expiry_and_bound(clock):
    cache = w.TTLCache(2)
    cache.put("one", 1, 2)
    cache.put("two", 2, 2)
    cache.put("three", 3, 2)
    assert cache.get("one") is None
    clock[0][0] += 3
    assert cache.get("two") is None

def test_single_flight_throttle_and_cached_response_latency(monkeypatch):
    entered, release = Event(), Event()
    calls = []
    def retrieve(*_, **options):
        calls.append(1)
        entered.set()
        assert release.wait(3)
        return dict(sources=[SOURCE])
    monkeypatch.setattr(w, "retrieve", retrieve)
    monkeypatch.setattr(w, "explain", lambda *_: good_cached_result())
    with ThreadPoolExecutor(max_workers=1) as pool:
        service = w.WebLessons(pool, Lock())
        assert service.start("key", MODULE, "easy", [])["status"] in ("queued", "searching")
        assert entered.wait(1)
        try:
            assert service.start("key", MODULE, "easy", [])["status"] in ("queued", "searching")
            assert service.start("different", MODULE, "easy", [])["status"] == "queued"
            assert service.cancel("different")
        finally:
            release.set()
        pool.submit(lambda: None).result(timeout=3)
        start = time.monotonic()
        assert service.start("key", MODULE, "easy", [])["cached"]
        assert time.monotonic() - start < .1
        assert len(calls) == 1

def test_api_preserves_pdf_after_web_failure(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "lesson_snapshot", lambda *a: (tmp_path, MODULE, "v1", tmp_path / "lesson.json"))
    monkeypatch.setattr(main, "load_chunks", lambda _: [dict(module_id="m1", text=TEXT)])
    monkeypatch.setattr(w, "retrieve", lambda *a, **kw: (_ for _ in ()).throw(w.WebError("Search is offline.")))
    path = "/api/documents/00000000-0000-0000-0000-000000000001/modules/m1"
    with TestClient(main.app) as client:
        assert client.get(path + "/web/easy").json()["status"] == "idle"
        assert client.post(path + "/web/easy").status_code == 202
        main.app.state.web_lessons.executor.submit(lambda: None).result(timeout=2)
        assert client.get(path + "/web/easy").json()["status"] == "error"
        assert client.get(path + "/lessons/easy").json()["status"] == "idle"
        assert client.post(path + "/web/invalid").status_code == 422

@pytest.mark.skipif(os.getenv("LIVE_WEB_OLLAMA") != "1", reason="Set LIVE_WEB_OLLAMA=1 with local Qwen running")
@pytest.mark.parametrize("level", w.FOCUS)
def test_live_qwen_known_facts_and_citations(level):
    started = time.monotonic()
    result = w.explain(MODULE, level, [dict(text=TEXT)], dict(sources=[SOURCE], warnings=[], query="binary search"))
    text = " ".join(s["text"] for s in result["sections"]).lower()
    assert "sorted" in text
    assert any(word in text for word in ("half", "divid", "logarithm"))
    assert "o(n²)" not in text and "o(n^2)" not in text
    for section in result["sections"]:
        assert section["citations"]
        for citation in section["citations"]:
            assert citation["source_id"] == "w1"
            assert w.clean_text(citation["quote"]).casefold() in w.clean_text(SOURCE["text"]).casefold()
    print(f"{level} live Qwen supplement elapsed {time.monotonic() - started:.2f}s")

def test_exact_topic_title_outranks_neighboring_wikipedia_topic(monkeypatch):
    monkeypatch.setattr(w.rag, "encoder", SemanticEncoder)
    exact = dict(SOURCE, url="https://en.wikipedia.org/wiki/Binary_search", title="Binary search")
    related = dict(SOURCE, url="https://en.wikipedia.org/wiki/Almost_binary_search", title="Almost binary search", text=TEXT + "Related topic.")
    results = w.rank_sources("Binary search", [related, exact])
    assert results[0]["url"] == exact["url"]

FIND_MODULE = dict(title="Performance of Find Algorithm", parent_topic="UNIT 2: DISJOINT SETS",
                   topics=[dict(title="Performance of Find Algorithm")])

FIND_PDF = [dict(text="Each find follows parent pointers to the root. A find at level i takes O(i) after n-1 union operations.")]

FIND_TEXT = ("Union-Find is a disjoint-set data structure. The find operation follows parent pointers to a root. "
             "Path compression makes visited nodes point to the root. With union by rank the amortized complexity "
             "is O(alpha(n)), where alpha is the inverse Ackermann function. ")

FIND_SOURCE = dict(SOURCE, title="Disjoint-set data structure", url="https://en.wikipedia.org/wiki/Disjoint-set_data_structure", text=FIND_TEXT * 3)

def test_find_domain_is_inferred_from_pdf_even_without_parent():
    profile = w.context_for(dict(FIND_MODULE, parent_topic=""), FIND_PDF)
    assert profile["dsu"]

def test_find_ranking_rejects_math_sets_sql_and_unrelated_find(monkeypatch):
    class Encoder:
        def embed_query(self, text): return [1., 0.]
        def embed_documents(self, texts): return [[1., 0.] for t in texts]
    monkeypatch.setattr(w.rag, "encoder", Encoder)
    wrong = [dict(FIND_SOURCE, url="https://en.wikipedia.org/wiki/Almost_disjoint_sets", title="Almost disjoint sets",
                  text="Almost disjoint sets have small intersection. Find complexity in math set theory. " * 4),
             dict(FIND_SOURCE, url="https://sql.org/find", title="Find algorithm SQL", text="Find SQL query performance and complexity. Parent database union queries. " * 4),
             dict(FIND_SOURCE, url="https://employment.org/find", title="Find work", text="Trade unions find job opportunities with complex salaries. " * 4)]
    profile = w.context_for(FIND_MODULE, FIND_PDF)
    ranked = w.rank_sources(profile["query"], wrong + [FIND_SOURCE], profile)
    assert len(ranked) == 1 and ranked[0]["url"] == FIND_SOURCE["url"]
    assert "compression" in ranked[0]["text"] and "complexity" in ranked[0]["text"]

def test_below_threshold_sources_are_rejected(monkeypatch):
    class Encoder:
        def embed_query(self, text): return [1., 0.]
        def embed_documents(self, texts): return [[0., 1.] for t in texts]
    monkeypatch.setattr(w.rag, "encoder", Encoder)
    profile = w.context_for(FIND_MODULE, FIND_PDF)
    assert not w.rank_sources(profile["query"], [FIND_SOURCE], profile)

def good_cached_result():
    generated=reply()
    return dict(status="ready", revision=w.REVISION, sections=[
                    dict(kind=kind, text=getattr(generated,kind), support_relevance=.9,
                         citations=[dict(source_id="w1", quote=TEXT[:80])])
                    for kind in ("topic_explanation","everyday_example","real_world_example")],
                sources=[dict(SOURCE, id="w1")])

@pytest.mark.parametrize("invalid", [dict(status="ready", sources=[], sections=[]),
    dict(status="partial", revision=w.REVISION, sources=[], sections=[{}]),
    dict(status="ready", revision=w.REVISION, sources=[dict(SOURCE,id="w1")], sections=[dict(text="x", citations=[])]),
dict(status="ready", revision=w.REVISION-1, sources=[dict(SOURCE,id="w1")], sections=good_cached_result()["sections"])])
def test_invalid_cached_supplement_is_evicted(invalid):
    with ThreadPoolExecutor(max_workers=1) as pool:
        service = w.WebLessons(pool, Lock())
        service.cache.put("key", invalid, 100)
        assert service.status("key")["status"] == "idle"
        assert service.cache.get("key") is None

def test_missing_quote_or_weak_support_never_validates():
    result = good_cached_result()
    assert w.valid_supplement(result)
    result["sections"][0]["citations"][0]["quote"] = ""
    assert not w.valid_supplement(result)
    result = good_cached_result()
    result["sections"][0]["support_relevance"] = .1
    assert not w.valid_supplement(result)

def test_no_evidence_skips_qwen_and_success_cache(monkeypatch):
    monkeypatch.setattr(w, "retrieve", lambda *a, **k: dict(sources=[]))
    def forbidden(*a, **k): pytest.fail("Qwen must not run without valid evidence")
    monkeypatch.setattr(w, "explain", forbidden)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service = w.WebLessons(pool, Lock())
        service.start("key", MODULE, "easy", [])
        pool.submit(lambda: None).result(timeout=2)
        assert service.status("key")["status"] == "error"
        assert service.cache.get("key") is None

def test_unrelated_generated_explanation_is_rejected_even_with_real_quote(monkeypatch):
    invalid=reply()
    invalid.topic_explanation="Baking bread requires flour and water and careful attention to the oven temperature."
    monkeypatch.setattr(gen,"generate",lambda *a,**k:invalid)
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    with pytest.raises(w.WebError,match="did not match"):
        w.explain(MODULE,"easy",[dict(text="Binary search")],dict(sources=[SOURCE],warnings=[],query="binary search"))

def test_failed_generation_is_not_cached_as_success(monkeypatch):
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE],timings={}))
    monkeypatch.setattr(w,"explain",lambda *a,**k:dict(status="ready",sections=[],sources=[]))
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,Lock())
        service.start("key",MODULE,"easy",[])
        pool.submit(lambda:None).result(timeout=2)
        assert service.cache.get("key") is None
        assert service.status("key")["status"]=="error"

def test_pure_set_theory_is_not_mistaken_for_union_find():
    module=dict(title="Disjoint sets",parent_topic="Set theory",topics=[dict(title="Set cardinality")])
    assert not w.context_for(module,[dict(text="Two sets are disjoint if their intersection is the empty set.")])["dsu"]

def test_citation_quotes_are_copied_from_evidence_not_generated(monkeypatch):
    assert "quote" not in w.Citation.model_json_schema()["properties"]
    monkeypatch.setattr(gen,"generate",lambda *a,**k:reply())
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    result=w.explain(MODULE,"easy",[dict(text="Binary search needs sorted input.")],
                     dict(sources=[SOURCE],warnings=[],query="binary search"))
    source=result["sources"][0]
    assert result["sections"][0]["citations"][0]["quote"]==source["text"]
    assert w.valid_supplement(result)

def test_live_output_schema_only_allows_supplied_web_source_ids():
    from pydantic import ValidationError
    schema=w.supplement_schema(("w1",))
    good=dict(topic_explanation="Find follows parent pointers to the root.", everyday_example="Everyday example: follow a group of links.",
              real_world_example="Real-world example: track connected network components.", source_ids=[dict(source_id="w1")], chunk_ids=["w1"])
    assert schema.model_validate(good).source_ids[0].source_id=="w1"
    for source_id in ["web1","p1","w2","invented"]:
        bad=dict(good,source_ids=[dict(source_id=source_id)])
        with pytest.raises(ValidationError):
            schema.model_validate(bad)

def test_inverse_ackermann_requires_combined_heuristics_and_amortized_wording():
    profile=w.context_for(FIND_MODULE,FIND_PDF)
    bad="Path compression makes find take O(α(n)) on average."
    assert w.factual_issue(profile,bad,FIND_TEXT)
    assert w.factual_issue(profile,"Path compression alone gives amortized O(α(n)) for find.",FIND_TEXT)
    good="Find with union by rank and path compression has amortized O(α(n)) cost."
    assert w.factual_issue(profile,good,FIND_TEXT) is None


@pytest.mark.parametrize("has_verified_bound", [True, False])
def test_concise_low_support_draft_uses_verified_bound_only_without_regeneration(monkeypatch, has_verified_bound):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    class Encoder:
        def embed_documents(self, texts):
            return [[1., 0.] if len(text) > 180 or "amortized" in text else [0., 1.] for text in texts]
    monkeypatch.setattr(w.rag, "encoder", Encoder)
    calls = []
    def generate(*args, **kwargs):
        calls.append(1)
        result = find_reply("Find follows parent pointers to the root, with path compression shortening future paths.")
        result.everyday_example = "Illustration: shortcut to a group's representative avoids retracing links."
        result.real_world_example = "Illustration: track connected components as network links are added."
        return result
    monkeypatch.setattr(gen, "generate", generate)
    source = FIND_SOURCE if has_verified_bound else dict(FIND_SOURCE, text="Union-Find uses parent pointers to a root. Path compression updates pointers. " * 5)
    args = (dict(FIND_MODULE, expanded=False), "easy", FIND_PDF, dict(sources=[source], warnings=[], query="union find"))
    if has_verified_bound:
        result = w.explain(*args)
        assert result["evidence_corrected"] and "amortized" in result["sections"][0]["text"]
        assert w.valid_supplement(result, w.context_for(FIND_MODULE, FIND_PDF))
    else:
        with pytest.raises(w.WebError, match="did not match its supporting evidence"):
            w.explain(*args)
    assert calls == [1]

def test_evidence_clipping_keeps_complexity_qualifiers():
    text="General introductory material. "*12+FIND_TEXT
    clipped=w.bounded_evidence_text(text,400,w.context_for(FIND_MODULE,FIND_PDF))
    assert "amortized" in clipped and "Ackermann" in clipped and "rank" in clipped

def test_incorrect_complexity_draft_gets_one_bounded_repair(monkeypatch):
    calls=[]
    bad="Find with path compression takes O(α(n)) on average."
    good="Find follows parent pointers to the root. Path compression shortens paths for later calls. The excerpt does not supply an amortized bound."
    def generate(schema,task,chunks,**options):
        calls.append((task,options["timeout_seconds"]))
        return find_reply(bad if len(calls)==1 else good)
    monkeypatch.setattr(gen,"generate",generate)
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    result=w.explain(FIND_MODULE,"expert",FIND_PDF,dict(sources=[dict(FIND_SOURCE,text="Union-Find is a disjoint-set data structure. Find uses parent pointers to the root. Path compression updates these pointers. "*4)],warnings=[],query="union find"))
    assert result["generation_attempts"]==2 and len(calls)==2
    assert calls[1][1]<=calls[0][1]<=90
    assert w.valid_supplement(result,w.context_for(FIND_MODULE,FIND_PDF))

def test_repeated_factual_failure_is_rejected_after_one_repair(monkeypatch):
    calls=[]
    def generate(*args,**options):
        calls.append(1)
        return find_reply("Find with path compression takes O(α(n)) on average.")
    monkeypatch.setattr(gen,"generate",generate)
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    with pytest.raises(w.WebError,match="amortized"):
        w.explain(FIND_MODULE,"expert",FIND_PDF,dict(sources=[dict(FIND_SOURCE,text="Union-Find is a disjoint-set data structure. Find uses parent pointers to the root. Path compression updates these pointers. "*4)],warnings=[],query="union find"))
    assert len(calls)==2

def test_general_linear_batch_find_claim_is_rejected():
    profile=w.context_for(FIND_MODULE,FIND_PDF)
    bad="Path compression and union by rank ensure the total time for n finds is O(n)."
    assert w.factual_issue(profile,bad,FIND_TEXT)
    good="With union by rank and path compression the amortized cost for n Finds is O(n alpha(n))."
    assert w.factual_issue(profile,good,FIND_TEXT) is None
    special="For a fixed height of 2, the total time for n finds is O(n)."
    assert w.factual_issue(profile,special,FIND_TEXT) is None

def test_known_bound_error_is_corrected_only_when_evidence_supplies_it(monkeypatch):
    bad=find_reply("The total time for n finds is O(n) due to path compression.")
    calls=[]
    def generate(*args,**kwargs): calls.append(1); return bad
    monkeypatch.setattr(gen,"generate",generate)
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    result=w.explain(FIND_MODULE,"intermediate",FIND_PDF,dict(sources=[FIND_SOURCE],warnings=[],query="union find"))
    assert result["evidence_corrected"] and len(calls)==1
    assert "O(m alpha(n))" in result["sections"][0]["text"]
    assert w.valid_supplement(result,w.context_for(FIND_MODULE,FIND_PDF))
    assert w.verified_find_clarification("expert","parent root","path compression with union by rank") is None

def test_plain_alpha_notation_is_valid_support_for_correct_combined_bound():
    profile=w.context_for(FIND_MODULE,FIND_PDF)
    support="With path compression and union by rank, Find has O(alpha(n)) amortized cost."
    text=w.verified_find_clarification("expert","Find follows parent pointers to the root.",support)["topic_explanation"]
    assert text and w.factual_issue(profile,text,support) is None

def test_complexity_excerpts_keep_heuristic_conditions_with_the_bound():
    condition="The combination of path compression with union by size reduces traversal costs."
    bound="The amortized running time is O(alpha(n)), using the inverse Ackermann function."
    text=condition+" "+("Unrelated historical background fills this paragraph. "*40)+bound
    excerpts=w.performance_excerpts(text)
    assert condition in excerpts and bound in excerpts
    assert all(excerpt in text for excerpt in excerpts)
    clarification=w.verified_find_clarification("expert","Find follows parent pointers to the root."," … ".join(excerpts))
    assert clarification and "union by size" in clarification["topic_explanation"]

def test_unsupported_memory_and_path_compression_claims_are_rejected():
    profile=w.context_for(FIND_MODULE,FIND_PDF)
    assert w.factual_issue(profile,"Find trades off tree height with memory usage.",FIND_TEXT)
    assert w.factual_issue(profile,"Path compression may not always minimize traversal depth.",FIND_TEXT)

def test_naive_worst_case_is_distinguished_from_combined_method():
    profile=w.context_for(FIND_MODULE,FIND_PDF)
    assert w.factual_issue(profile,"Find uses union by rank and path compression, with worst-case O(n).",FIND_TEXT)
    assert w.factual_issue(profile,"Without optimizations a naive Find can have worst-case O(n).",FIND_TEXT) is None


TAVILY_ROW=dict(url=SOURCE["url"],title=SOURCE["title"],content=TEXT,raw_content=TEXT,score=.95)


def mock_tavily(monkeypatch,responses):
    calls=[]
    @contextmanager
    def stream(method,url,**kwargs):
        calls.append(dict(method=method,url=url,**kwargs))
        response=responses[min(len(calls)-1,len(responses)-1)]
        if isinstance(response,Exception):
            raise response
        yield response
    monkeypatch.setattr(w.httpx,"stream",stream)
    return calls


def test_tavily_fixed_endpoint_secure_key_and_basic_request(monkeypatch):
    calls=mock_tavily(monkeypatch,[httpx.Response(200,json={"results":[TAVILY_ROW],"usage":{"credits":1}})])
    result=w.tavily_search("Binary search",time.monotonic()+5)
    assert result["results"]
    call=calls[0]
    assert call["url"]=="https://api.tavily.com/search" and call["method"]=="POST"
    assert call["headers"]["Authorization"]=="Bearer test-only-key"
    assert "api_key" not in call["json"]
    assert call["json"]["search_depth"]=="basic" and call["json"]["auto_parameters"] is False
    assert call["json"]["include_answer"] is False
    assert call["json"]["include_raw_content"]=="text"
    assert call["json"]["include_domains_mode"]=="prefer"
    assert call["follow_redirects"] is False and call["trust_env"] is False


def test_missing_key_keeps_pdf_available_without_network(monkeypatch,tmp_path):
    monkeypatch.delenv("TAVILY_API_KEY")
    monkeypatch.setattr(w.httpx,"stream",lambda *a,**k:pytest.fail("Missing key must not send a request"))
    with pytest.raises(w.WebError,match="TAVILY_API_KEY"):
        w.tavily_search("find",time.monotonic()+5)
    w._ENV_FILE.write_text("TAVILY_API_KEY=private-test-key\n")
    assert w.tavily_key()=="private-test-key"


@pytest.mark.parametrize("key",["secret\nheader","secret value","secret\x00", "nonascii-α"])
def test_invalid_key_does_not_reach_http_or_error_text(monkeypatch,key):
    monkeypatch.setenv("TAVILY_API_KEY",key) if "\x00" not in key else monkeypatch.setattr(w.os,"getenv",lambda name,default="":key if name=="TAVILY_API_KEY" else default)
    with pytest.raises(w.WebError) as caught:
        w.tavily_key()
    assert key not in str(caught.value)


@pytest.mark.parametrize("status",[401,403,402,432,433])
def test_tavily_auth_and_quota_failures_are_permanent_and_safe(monkeypatch,clock,status):
    calls=mock_tavily(monkeypatch,[httpx.Response(status,json={"error":"test-only-key must never be logged"})])
    with pytest.raises(w.WebError) as caught:
        w.tavily_search("find",200)
    assert len(calls)==1 and caught.value.transient is False
    assert "test-only-key" not in str(caught.value)
    assert ("quota" in str(caught.value) or "credits" in str(caught.value)) if status in (402,432,433) else "API key" in str(caught.value)
    with pytest.raises(w.WebError):
        w.tavily_search("another module",200)
    assert len(calls)==1


@pytest.mark.parametrize("status",[429,503,434])
def test_tavily_backoff_retry_after_and_max_retries(monkeypatch,clock,status):
    calls=mock_tavily(monkeypatch,[httpx.Response(status,headers={"Retry-After":"2"})])
    with pytest.raises(w.WebError):w.tavily_search("find",200)
    assert len(calls)==4 and clock[1]==[2.,2.,2.]


def test_tavily_transient_retry_can_succeed(monkeypatch,clock):
    calls=mock_tavily(monkeypatch,[httpx.Response(503),httpx.Response(200,json={"results":[TAVILY_ROW]})])
    assert w.tavily_search("find",200)["results"]
    assert len(calls)==2


def test_tavily_connect_failure_retries_but_ambiguous_read_timeout_does_not(monkeypatch,clock):
    calls=mock_tavily(monkeypatch,[httpx.ConnectError("offline")])
    with pytest.raises(w.WebError):w.tavily_search("find",200)
    assert len(calls)==4
    calls=mock_tavily(monkeypatch,[httpx.ReadTimeout("timeout")])
    with pytest.raises(w.WebError,match="timed out"):w.tavily_search("find",200)
    assert len(calls)==1


@pytest.mark.parametrize("response",[httpx.Response(200,content=b"invalid json"),httpx.Response(200,json=[]),
    httpx.Response(200,json={"results":{}}),httpx.Response(302,headers={"Location":"https://other.org/"}),
    httpx.Response(200,content=b"x"*1500001)])
def test_tavily_invalid_responses_and_redirects_are_rejected(monkeypatch,response):
    calls=mock_tavily(monkeypatch,[response])
    with pytest.raises(w.WebError):w.tavily_search("find",time.monotonic()+5)
    assert len(calls)==1


def test_tavily_source_normalization_rejects_unsafe_empty_and_low_score_results():
    invalid=[dict(TAVILY_ROW,url="http://127.0.0.1"),dict(TAVILY_ROW,raw_content="",content=""),
             dict(TAVILY_ROW,score=.05),dict(TAVILY_ROW,score="bad"),None]
    sources=w.tavily_sources({"results":invalid+[dict(TAVILY_ROW,raw_content=None)]})
    assert len(sources)==1 and sources[0]["text"]==w.clean_text(TEXT)
    assert sources[0]["evidence_type"]=="tavily"


def test_context_query_and_paid_evidence_are_shared_across_all_modes(monkeypatch):
    calls=mock_tavily(monkeypatch,[httpx.Response(200,json={"results":[TAVILY_ROW],"usage":{"credits":1}})])
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    query=w.search_query(MODULE,[dict(text=TEXT)])
    assert "Binary search" in query and "Sorted arrays" in query
    first=w.retrieve(MODULE,"easy",lambda _:None,[dict(text=TEXT)])
    for level in ("intermediate","expert"):
        result=w.retrieve(MODULE,level,lambda _:None,[dict(text=TEXT)],refresh=True)
        assert result["cached"] and result["credits_consumed"]==0
        assert result["sources"]==first["sources"]
    assert len(calls)==1 and first["credits_consumed"]==1

def test_search_query_stays_focused_on_topic_context():
    module = dict(title="The first virtual 3D sound generator was developed by Crystal River",
                  topics=[dict(title="Convolvotron")])
    query = w.search_query(module, [dict(text="Crystal River developed the Convolvotron in 1988.")])
    assert "Crystal River" in query and "Convolvotron" in query
    assert "worked examples implementation applications" not in query


def test_empty_or_irrelevant_results_never_cache_or_generate(monkeypatch):
    calls=mock_tavily(monkeypatch,[httpx.Response(200,json={"results":[]})])
    for _ in range(2):
        with pytest.raises(w.WebError,match="no search results"):
            w.retrieve(MODULE,"easy",lambda _:None)
    assert len(calls)==2 and not w._search_cache.rows


def test_evidence_expiration_triggers_one_new_paid_search(monkeypatch,clock):
    monkeypatch.setenv("WEB_SEARCH_CACHE_TTL","30")
    calls=mock_tavily(monkeypatch,[httpx.Response(200,json={"results":[TAVILY_ROW]})])
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    w.retrieve(MODULE,"easy",lambda _:None)
    clock[0][0]+=31
    w.retrieve(MODULE,"expert",lambda _:None)
    assert len(calls)==2


def test_regenerate_refreshes_model_text_without_new_tavily_credits(monkeypatch,clock):
    calls=mock_tavily(monkeypatch,[httpx.Response(200,json={"results":[TAVILY_ROW],"usage":{"credits":1}})])
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    generated=[]
    def explain(*args):generated.append(1);return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,Lock())
        service.start("key",MODULE,"easy",[])
        pool.submit(lambda:None).result(timeout=2)
        assert service.status("key")["status"]=="ready"
        clock[0][0]+=4
        service.start("key",MODULE,"easy",[],regenerate=True)
        pool.submit(lambda:None).result(timeout=2)
        result=service.status("key")
        assert result["evidence_cached"] and result["credits_consumed"]==0
    assert len(calls)==1 and len(generated)==2


def test_tavily_phase_timings_are_separate(monkeypatch,clock):
    def search(*args):clock[0][0]+=.5;return {"results":[TAVILY_ROW]}
    def sources(*args):clock[0][0]+=.25;return [SOURCE]
    def rank(*args):clock[0][0]+=.125;return [SOURCE]
    monkeypatch.setattr(w,"tavily_search",search)
    monkeypatch.setattr(w,"tavily_sources",sources)
    monkeypatch.setattr(w,"rank_sources",rank)
    evidence=w.retrieve(MODULE,"easy",lambda _:None)
    assert evidence["timings"]==dict(search_seconds=.5,preparation_seconds=.25,ranking_seconds=.125)


def wait_for_web_state(service,key,states):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        state=service.status(key)
        if state["status"] in states:
            return state
        time.sleep(.005)
    pytest.fail(f"Web job did not reach {states}: {service.status(key)}")


def test_evidence_persists_across_restart_and_all_modes_without_search(monkeypatch, tmp_path):
    calls = mock_tavily(monkeypatch, [httpx.Response(200, json={"results": [TAVILY_ROW], "usage": {"credits": 1}})])
    monkeypatch.setattr(w.rag, "encoder", SemanticEncoder)
    directory = tmp_path / "evidence"
    monkeypatch.setattr(w, "_search_cache", w.TTLCache(directory=directory))
    first = w.retrieve(MODULE, "easy", lambda _: None, [dict(text=TEXT)])
    assert not first["cached"]
    # A wording/generation revision must not spend another search credit.
    monkeypatch.setattr(w, "REVISION", w.REVISION + 1)
    for level in ("easy", "intermediate", "expert"):
        monkeypatch.setattr(w, "_search_cache", w.TTLCache(directory=directory))
        result = w.retrieve(MODULE, level, lambda _: None, [dict(text=TEXT)])
        assert result["cached"] and result["credits_consumed"] == 0
        assert result["revision"] == w.EVIDENCE_REVISION
    assert len(calls) == 1


def test_valid_supplement_persists_but_failures_do_not(monkeypatch, tmp_path):
    monkeypatch.setattr(w, "retrieve", lambda *a, **k: dict(sources=[SOURCE]))
    monkeypatch.setattr(w, "explain", lambda *a: good_cached_result())
    with ThreadPoolExecutor(max_workers=1) as pool:
        service = w.WebLessons(pool, Lock(), cache_dir=tmp_path)
        service.start("valid", MODULE, "easy", [])
        pool.submit(lambda: None).result(2)
        restarted = w.WebLessons(pool, Lock(), cache_dir=tmp_path)
        assert restarted.status("valid")["cached"]
        monkeypatch.setattr(w, "retrieve", lambda *a, **k: (_ for _ in ()).throw(w.WebError("offline")))
        restarted.start("failed", MODULE, "expert", [])
        pool.submit(lambda: None).result(5)
        assert restarted.status("failed")["status"] == "error"
        assert not restarted.cache.file("failed").exists()
        assert w.WebLessons(pool, Lock(), cache_dir=tmp_path).status("failed")["status"] == "idle"


def test_more_detail_has_separate_cache_reuses_existing_full_and_preserves_concise_after_failure(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setenv("WEB_REQUEST_INTERVAL", "1")
    doc = "00000000-0000-0000-0000-000000000003"
    directory = tmp_path/doc
    directory.mkdir()
    (directory/"meta.json").write_text(json.dumps(dict(id=doc, status="ready", created=1)))
    (directory/"knowledge.json").write_text(json.dumps(dict(subject="Algorithms", modules=[dict(MODULE, topics=[dict(title="Binary search", chunk_ids=["c1"])])])))
    (directory/"chunks.json").write_text(json.dumps([dict(id="c1", text=TEXT, module_id="m1")]))
    calls = []
    monkeypatch.setattr(w, "retrieve", lambda *a, **k: dict(sources=[SOURCE]))
    def explain(module, level, *args, **kwargs):
        calls.append(module["expanded"])
        return dict(good_cached_result(), expanded=module["expanded"])
    monkeypatch.setattr(w, "explain", explain)
    route = f"/api/documents/{doc}/modules/m1/web/easy"
    with TestClient(main.app) as client:
        client.post(route+"?expanded=true")
        main.app.state.web_lessons.executor.submit(lambda: None).result(3)
        full = client.get(route+"?expanded=true").json()
        assert full["status"] == "ready" and full["expanded"]
        client.post(route)
        assert client.get(route).json()["status"] == "ready" and calls == [True]
        assert main.web_lesson_context(doc, "m1", "easy")[0] != main.web_lesson_context(doc, "m1", "easy", True)[0]
        client.post(route+"?regenerate=true")
        main.app.state.web_lessons.executor.submit(lambda: None).result(3)
        assert client.get(route).json()["expanded"] is False and calls == [True, False]
        assert client.get(route+"?expanded=true").json()["expanded"] is True
        def fail(*a, **k):
            raise gen.GenerationError("timeout", 504)
        monkeypatch.setattr(w, "explain", fail)
        client.post(route+"?expanded=true&regenerate=true")
        main.app.state.web_lessons.executor.submit(lambda: None).result(3)
        assert client.get(route+"?expanded=true").json()["error_code"] == "model_timeout"
        assert client.get(route).json()["status"] == "ready"


@pytest.mark.parametrize("level", ["easy", "intermediate", "expert"])
def test_schema_and_cache_validation_allow_needed_detail_with_a_shared_resource_guard(level):
    result = good_cached_result()
    result["level"] = level
    text = ("Binary search halves a sorted array interval. " * 50).strip()
    result["sections"][0]["text"] = text
    assert len(text) > 1600 and w.valid_supplement(result)
    limit = w.supplement_schema(("w1",), level).model_json_schema()["properties"]["topic_explanation"]["maxLength"]
    assert limit == 24000
    result["sections"][0]["text"] = ("Binary search. " * (limit // 10 + 1)).strip()
    assert not w.valid_supplement(result)


def test_web_uses_pdf_generation_queue_and_recovers_from_stream_failure(monkeypatch):
    from lesson_queue import LessonExecutor
    entered, release = Event(), Event()
    model = Lock()
    monkeypatch.setattr(w, "retrieve", lambda *a, **k: dict(sources=[SOURCE]))
    attempts = []
    def explain(*args, on_progress):
        assert model.locked()
        on_progress(dict(draft=dict(topic_explanation="Binary search halves a sorted interval.")))
        attempts.append(1)
        if len(attempts) == 1:
            raise gen.GenerationError("stream timed out", 504)
        return good_cached_result()
    monkeypatch.setattr(w, "explain", explain)
    def pdf():
        with model:
            entered.set()
            assert release.wait(3)
    with LessonExecutor() as queue, ThreadPoolExecutor(max_workers=1) as pool:
        queue.submit_key("pdf", 1, pdf)
        assert entered.wait(1)
        service = w.WebLessons(pool, model, queue)
        service.start("first", MODULE, "easy", [])
        try:
            assert wait_for_web_state(service, "first", {"waiting"})["message"] == "Waiting for model availability"
            assert not attempts
            assert service.start("first", MODULE, "easy", [])["status"] == "waiting"
        finally:
            release.set()
        pool.submit(lambda: None).result(3)
        assert service.status("first")["error_code"] == "model_timeout"
        service.start("second", MODULE, "intermediate", [])
        pool.submit(lambda: None).result(5)
        assert service.status("second")["status"] == "ready"
        assert not model.locked() and len(attempts) == 2


def test_first_click_waits_past_old_15_second_limit_and_generates(monkeypatch,clock):
    class Model:
        def __init__(self):self.calls=[];self.held=False
        def acquire(self,timeout):
            self.calls.append(timeout)
            clock[0][0]+=10
            if len(self.calls)<4:return False
            self.held=True
            return True
        def release(self):assert self.held;self.held=False
    model=Model();generated=[]
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    def explain(*args):
        assert model.held;generated.append(1);return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,model)
        service.start("first-click",MODULE,"easy",[])
        pool.submit(lambda:None).result(timeout=2)
        result=service.status("first-click")
        assert result["status"]=="ready" and generated==[1]
        assert result["timings"]["model_wait_seconds"]>15
        assert model.calls==[.1]*4 and not model.held
        assert not service.jobs and service.active is None


def test_concurrent_and_duplicate_jobs_queue_without_manual_retry(monkeypatch,clock):
    entered,release=Event(),Event();calls=[];model=Lock()
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    def explain(module,level,*args):
        assert model.locked();calls.append(level)
        if level=="easy":entered.set();assert release.wait(3)
        clock[0][0]+=4
        return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,model)
        service.start("one",MODULE,"easy",[])
        assert entered.wait(1)
        try:
            assert service.start("one",MODULE,"easy",[])["status"]=="generating"
            assert service.start("two",MODULE,"expert",[])["status"]=="queued"
            assert service.status("two")["message"]=="Waiting for model availability"
        finally:release.set()
        pool.submit(lambda:None).result(timeout=3)
        assert calls==["easy","expert"]
        assert all(service.status(key)["status"]=="ready" for key in ("one","two"))
        assert not model.locked() and not service.jobs


@pytest.mark.parametrize("failure,code",[(gen.GenerationError("timeout",504),"model_timeout"),
    (gen.GenerationError("Ollama unavailable",503),"model_unavailable"),
    (gen.GenerationError("invalid output",502),"model_failure"),
    (w.WebError("invalid evidence"),"evidence_validation"),(RuntimeError("unexpected"),"worker_failure")])
def test_model_lock_and_job_recover_after_failures(monkeypatch,clock,failure,code):
    model=Lock();calls=[]
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    def explain(*args):
        calls.append(1)
        assert model.locked()
        if len(calls)==1:raise failure
        return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,model)
        service.start("key",MODULE,"easy",[])
        pool.submit(lambda:None).result(timeout=2)
        state=service.status("key")
        assert state["status"]=="error" and state["error_code"]==code
        assert not model.locked() and not service.jobs and service.active is None
        clock[0][0]+=11
        service.start("key",MODULE,"easy",[])
        pool.submit(lambda:None).result(timeout=2)
        assert service.status("key")["status"]=="ready"
        assert not model.locked() and len(calls)==2


def test_cancel_waiting_job_preserves_other_tasks_model_lock(monkeypatch):
    entered=Event();model=Lock();model.acquire()
    class SignalledModel:
        def acquire(self,timeout):entered.set();return model.acquire(timeout=timeout)
        def release(self):model.release()
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    monkeypatch.setattr(w,"explain",lambda *args:pytest.fail("Cancelled request must not generate"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,SignalledModel())
        try:
            service.start("waiting",MODULE,"easy",[])
            assert entered.wait(1)
            assert service.status("waiting")["status"]=="waiting"
            assert service.cancel("waiting")
            pool.submit(lambda:None).result(timeout=2)
            assert service.status("waiting")["status"]=="cancelled"
            assert model.locked() and not service.jobs and service.active is None
        finally:model.release();service.close()


def test_cancel_pending_future_clears_registration_and_allows_same_key(monkeypatch):
    entered,release=Event(),Event()
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    monkeypatch.setattr(w,"explain",lambda *a:good_cached_result())
    with ThreadPoolExecutor(max_workers=1) as pool:
        def hold_worker():entered.set();assert release.wait(3)
        pool.submit(hold_worker);assert entered.wait(1)
        service=w.WebLessons(pool,Lock())
        try:
            assert service.start("key",MODULE,"easy",[])["status"]=="queued"
            assert service.cancel("key")
            assert not service.jobs
            assert service.start("key",MODULE,"easy",[])["status"]=="queued"
        finally:release.set()
        pool.submit(lambda:None).result(timeout=2)
        assert service.status("key")["status"]=="ready" and not service.jobs


def test_cancel_in_flight_releases_model_before_next_queued_request(monkeypatch,clock):
    entered,release=Event(),Event();model=Lock()
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    def explain(module,level,*args):
        assert model.locked()
        if level=="easy":entered.set();assert release.wait(3)
        clock[0][0]+=4
        return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,model)
        service.start("cancel",MODULE,"easy",[]);assert entered.wait(1)
        try:
            service.start("next",MODULE,"expert",[])
            service.cancel("cancel")
            assert model.locked()  # The still-running HTTP request retains ownership.
        finally:release.set()
        pool.submit(lambda:None).result(timeout=3)
        assert service.status("cancel")["status"]=="cancelled"
        assert service.cache.get("cancel") is None
        assert service.status("next")["status"]=="ready" and not model.locked()


def test_shutdown_cancels_waiting_and_queued_jobs_without_stale_locks(monkeypatch):
    entered=Event();model=Lock();model.acquire()
    class SignalledModel:
        def acquire(self,timeout):entered.set();return model.acquire(timeout=timeout)
        def release(self):model.release()
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE]))
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,SignalledModel())
        try:
            service.start("one",MODULE,"easy",[]);assert entered.wait(1)
            service.start("two",MODULE,"expert",[])
            service.close()
            pool.submit(lambda:None).result(timeout=2)
            assert not service.jobs and service.active is None and model.locked()
            assert service.start("closed",MODULE,"easy",[])["error_code"]=="worker_unavailable"
        finally:model.release()


def test_already_cancelled_future_callback_does_not_reenter_state_lock():
    from concurrent.futures import Future
    from threading import Thread
    class Executor:
        def submit(self,*a):future=Future();future.cancel();return future
    service=w.WebLessons(Executor(),Lock());results=[]
    thread=Thread(target=lambda:results.append(service.start("key",MODULE,"easy",[])),daemon=True)
    thread.start();thread.join(2)
    assert not thread.is_alive() and results[0]["status"]=="cancelled"
    assert not service.jobs


@pytest.mark.parametrize("level",["easy","intermediate","expert"])
def test_supplement_ollama_thinking_and_cpu_context_options(monkeypatch,level):
    monkeypatch.setenv("OLLAMA_MODEL","qwen3:1.7b")
    monkeypatch.setenv("OLLAMA_NUM_CTX","8192")
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    calls=[]
    def generate(schema,task,chunks,**options):
        timeout=options.pop("timeout_seconds")
        assert timeout<=90
        payload,_=gen.request_payload(schema,task,chunks,**options)
        calls.append(payload)
        return reply()
    monkeypatch.setattr(gen,"generate",generate)
    w.explain(MODULE,level,[dict(text="Binary search uses sorted input.")],dict(sources=[SOURCE],warnings=[],query="binary search"))
    payload=calls[0]
    assert payload["think"] is False and payload["truncate"] is False
    assert payload["options"]["num_ctx"]==4096
    assert 1<=payload["options"]["num_thread"]<=4
    assert payload["options"]["num_predict"]==gen.mode_budget(level)
    assert gen.model_context()==8192  # PDF request configuration is unchanged.


def test_more_information_api_queues_behind_pdf_and_processes_concurrent_modes(tmp_path,monkeypatch,clock):
    from fastapi.testclient import TestClient
    from threading import Thread
    import main
    model=Lock();pdf_entered,pdf_release=Event(),Event();generated=[];retrieved=[]
    monkeypatch.setattr(main,"ROOT",tmp_path)
    monkeypatch.setattr(main,"inference",model)
    monkeypatch.setattr(main,"lesson_snapshot",lambda *a:(tmp_path,MODULE,"v1",tmp_path/"lesson.json"))
    monkeypatch.setattr(main,"load_chunks",lambda _:[dict(module_id="m1",text=TEXT)])
    def retrieve(*args,**kwargs):retrieved.append(1);return dict(sources=[SOURCE])
    monkeypatch.setattr(w,"retrieve",retrieve)
    def explain(module,level,*args,**kwargs):
        assert model.locked()
        generated.append(level);clock[0][0]+=4
        return good_cached_result()
    monkeypatch.setattr(w,"explain",explain)
    def pdf_generation():
        with model:pdf_entered.set();assert pdf_release.wait(10)
    thread=Thread(target=pdf_generation,daemon=True);thread.start();assert pdf_entered.wait(1)
    path="/api/documents/00000000-0000-0000-0000-000000000001/modules/m1/web/"
    try:
        with TestClient(main.app) as client:
            assert client.post(path+"easy").status_code==202
            service=main.app.state.web_lessons
            key=main.web_lesson_context("00000000-0000-0000-0000-000000000001","m1","easy")[0]
            assert wait_for_web_state(service,key,{"waiting"})["message"]=="Waiting for model availability"
            assert client.post(path+"easy").json()["status"]=="waiting"
            assert client.post(path+"expert").json()["status"]=="queued"
            clock[0][0]+=20
            pdf_release.set()
            service.executor.submit(lambda:None).result(timeout=3)
            for level in ("easy","expert"):
                response=client.get(path+level).json()
                assert response["status"]=="ready" and response["sections"][0]["citations"]
            assert generated==["easy","expert"] and len(retrieved)==2
            assert not model.locked() and not service.jobs
    finally:
        pdf_release.set();thread.join(2)


def test_real_generation_http_timeout_releases_lock_and_next_request_succeeds(monkeypatch,clock):
    model=Lock();requests=[]
    monkeypatch.setenv("OLLAMA_MODEL","qwen3:1.7b")
    monkeypatch.setattr(w.rag,"encoder",SemanticEncoder)
    monkeypatch.setattr(w,"retrieve",lambda *a,**k:dict(sources=[SOURCE],warnings=[],query="Binary search"))
    def post(url,**options):
        requests.append(options["json"])
        assert model.locked() and options["json"]["think"] is False
        if len(requests)==1:raise httpx.ReadTimeout("simulated Ollama timeout")
        return httpx.Response(200,json={"message":{"content":reply().model_dump_json()}})
    monkeypatch.setattr(gen.httpx,"post",post)
    with ThreadPoolExecutor(max_workers=1) as pool:
        service=w.WebLessons(pool,model)
        service.start("key",MODULE,"easy",[dict(text=TEXT)])
        pool.submit(lambda:None).result(timeout=2)
        assert service.status("key")["error_code"]=="model_timeout"
        assert not model.locked() and not service.jobs
        clock[0][0]+=11
        service.start("key",MODULE,"easy",[dict(text=TEXT)])
        pool.submit(lambda:None).result(timeout=2)
        assert service.status("key")["status"]=="ready" and not model.locked()
        assert len(requests)==2
