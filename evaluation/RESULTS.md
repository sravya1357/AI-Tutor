# Hybrid RAG evaluation

The benchmark uses 40 verifiable questions from DAA - Unit 1.pdf, with 20 tuning and 20 held-out questions. Each case records an answer, physical PDF page, and a quote that locates supporting text. Codex authored the labels from direct PDF inspection. Independent human review is outstanding. The [dataset](questions.json) and dashboard JSON exports include individual cases and results.

## Measured outcomes

| Held-out metric at K=2 | Baseline RRF | Selected weighted-score fusion |
| --- | ---: | ---: |
| Precision | 40% | 40% |
| Recall | 80% | 80% |
| Hit rate | 80% | 80% |
| MRR | 0.725 | 0.775 |
| NDCG | 0.745 | 0.782 |

The tuning run selected K=2 and 75% semantic weight. It retained 256 tokens, no overlap, and the 95th-percentile semantic breakpoint after comparing four chunk configurations. The production change from K=4 to K=2 reduces held-out recall from 85% to 80%. At K=4 the optimized ranker reaches 90% recall and 0.828 NDCG. Some apparent misses involve alternate relevant pages, which the fixed page-and-quote rubric does not credit.

| Performance measure | Baseline | Optimized |
| --- | ---: | ---: |
| Index build | 19.78 s | 14.88 s |
| Warm hybrid retrieval, median | 2.79 ms | 1.63 ms |
| Four sampled Qwen answers, median | 101.34 s | 50.92 s |
| Peak Python build RSS | 448.84 MiB | 450.45 MiB |

Timing reflects this device and run. Build RSS excludes Ollama. Answer latency includes the shorter answer prompt and smaller retrieval context. Both versions index 113 chunks. All chunks are assigned to topics, and the 14 modules fit the 20-module limit. The module audit flags mixed-topic sections, and image-only content still requires inspection of the original page.

Four answer pairs were checked against the source. The first optimized draft added unsupported rationale to the identifier answer. That output is retained, and the revised factual prompt was rerun. RAGAS uses Qwen as its own judge. Consult the dashboard and raw reports for completed scores and missing values. The sample is too small to support a general accuracy claim.

## Reproduce locally

Use the benchmark document UUID displayed by the API. Keep the split and tuning rule fixed before examining held-out scores.

```powershell
$id = (Invoke-RestMethod http://127.0.0.1:8000/api/documents | Where-Object name -eq 'DAA - Unit 1.pdf' | Select-Object -First 1).id
.\.venv\Scripts\python.exe evaluate.py baseline $id
.\.venv\Scripts\python.exe evaluate.py tune $id
.\.venv\Scripts\python.exe evaluate.py test $id
.\.venv\Scripts\python.exe evaluate.py performance $id
.\.venv\Scripts\python.exe evaluate.py answers $id --variant baseline
.\.venv\Scripts\python.exe evaluate.py answers $id --variant optimized
```

For local RAGAS, create a separate evaluation environment and add the application packages to its import path. This keeps optional judge dependencies out of the running app.

```powershell
.\.venv\Scripts\python.exe -m venv evaluation\.venv
$appPackages = Join-Path (Get-Location).Path '.venv\Lib\site-packages'
Set-Content -LiteralPath evaluation\.venv\Lib\site-packages\application-packages.pth -Value $appPackages -Encoding ascii
evaluation\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
evaluation\.venv\Scripts\python.exe evaluate.py ragas $id --variant baseline --cases q02,q24
evaluation\.venv\Scripts\python.exe evaluate.py ragas $id --variant optimized --cases q02,q24
```

The replacement index is deployed for the evaluated PDF. Its original collection and files were retained as a backup. Stage reports live under `evaluation/reports/<document-id>`.
