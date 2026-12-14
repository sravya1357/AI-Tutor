"""Isolated method timings and embedding reuse checks, without LLM generation."""
import time
from statistics import mean

import numpy as np

from evaluation.harness import HERE, baseline_module, build, dataset, read, write


def percentile(values):
    return dict(p50_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),
                mean_ms=mean(values),samples=len(values))


def run_performance(document):
    import pipeline
    selected = read(HERE/"reports"/document.name/"selection.json")
    results = {}
    # Same questions, already-loaded MiniLM, sequential execution, same candidate pool.
    cases = dataset(document)["cases"][:10]
    for stage in ("baseline","optimized"):
        module = baseline_module() if stage=="baseline" else pipeline
        label = "baseline" if stage=="baseline" else selected["label"]
        config = None if stage=="baseline" else selected["chunk_config"]
        chunks, collection, _ = build(document,label,module,config)
        index = module.keyword_index(chunks)
        model = module.encoder()
        modes = {}
        for mode in ("semantic","keyword","hybrid"):
            cold, warm = [], []
            for case in cases:
                if hasattr(model.embed_query,"cache_clear"):
                    model.embed_query.cache_clear()
                if hasattr(model,"document_cache"):
                    model.document_cache.pop(case["question"],None)
                kwargs = {} if stage=="baseline" else selected["retrieval_kwargs"]
                t = time.perf_counter()
                module.rankings(collection,chunks,index,case["question"],model,selected["k"],mode,**kwargs)
                cold.append((time.perf_counter()-t)*1000)
                for _ in range(3):
                    t = time.perf_counter()
                    module.rankings(collection,chunks,index,case["question"],model,selected["k"],mode,**kwargs)
                    warm.append((time.perf_counter()-t)*1000)
            modes[mode] = dict(cold=percentile(cold),warm=percentile(warm))
        texts = [module.embedding_text(c,model) for c in chunks[:16]]
        if hasattr(model,"document_cache"):
            for text in texts:
                model.document_cache.pop(text,None)
        t = time.perf_counter()
        model.embed_documents(texts)
        first = time.perf_counter()-t
        t = time.perf_counter()
        model.embed_documents(texts)
        repeat = time.perf_counter()-t
        results[stage] = dict(retrieval=modes,embedding_batch_16_seconds=first,
                              embedding_repeat_batch_16_seconds=repeat)
    result = dict(protocol="10 identical tuning questions, one cold-query measurement and three warm measurements per method. "
                           "Cold query clears only query embeddings, not document features, OS cache or model. "
                           "Embedding batch measurements use 16 texts. These are observations on one machine, not a statistical guarantee.",
                  stages=results)
    write(HERE/"reports"/document.name/"performance.json",result)
    return result
