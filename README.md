# AI Tutor – Structured Knowledge Engine

A single-user local study dashboard for text-based academic PDFs. The implementation follows three stages.

1. Extract pages and headings, split passages, then index them for local search.
2. Expose progress, grounded Q&A and reusable validated JSON through FastAPI.
3. Connect the React dashboard and exercise the API and browser workflow.

## Adaptive learning

Expand **Knowledge** in the sidebar, expand a PDF, then select a module. The **Easy** lesson opens automatically. Select **Intermediate** or **Expert** to open that lesson. Each tab displays saved content or starts generating it when needed. The app keeps the same topic order across the three levels. Use **All source notes** to return to the original module notes, downloads and topic expansion. Retrieval Explorer and Evaluation are available under the Dashboard's document tools.

Easy chooses introductory passages within each topic and prompts for simple definitions, explanations and clearly labeled analogies. Intermediate uses a broader set of technical passages and requests PDF-supported formulas, algorithms and examples. Both rank passages with module-filtered hybrid retrieval. Expert walks the module's source sections in document order, including sections that a top-K search would miss. It sends bounded batches to the same Qwen model and publishes each completed section. Generated illustrations, supplementary explanations and practice questions are displayed separately from cited PDF text. Expand **PDF sources** to see the evidence and open its original pages.

Generation runs locally in a background queue. Cached lessons reopen without a model call. The disk cache is scoped to the document, module, learning level, and version of the source index and model configuration. Changing levels leaves any running lesson in the queue, and **Resume lesson** reuses completed sections after an interruption. Expert can take longer because it processes every source section. Text extraction may only capture a title for image-based pages. In those cases, open the PDF source to inspect the diagram.

The module displays labeled PDF excerpts while a new lesson is being prepared. Requested levels take turns between generated sections. Expert groups adjacent passages from the same topic into bounded batches. On DAA Unit 1, the new plan covers all 113 indexed chunks in 41 batches, down from 94. Sections containing only headings can point directly to the original PDF page without calling Qwen.

The preview also changes with the level. Easy highlights an introductory passage, Intermediate selects a technical excerpt, and Expert lists source sections for analysis. Generated lessons contain a dedicated **Key idea**, **Method or worked detail**, or **Technical analysis** field. Visual sections with only headings or numeric traces open the original PDF image and provide a level-specific study activity without a model call. The lesson format changed, so older saved explanations are regenerated when opened.

With the newer format, the three Selection Sort activities became available in 0.93, 0.15 and 0.02 seconds through the frontend API. The text-based runtimes module took about 55, 68 and 71 seconds for Easy, Intermediate and Expert respectively, compared with 87, 83 and 85 seconds in the earlier run. All three text lessons cited page 71 and produced different teaching details. Expert correctly identified missing derivations, but its wording about the scope of quadratic complexity was imprecise. These are single-module measurements on this device. CPU load and model warm-up affect the times.

In a follow-up latency check, the Selection Sort Expert section processed pages 20 and 21 in one Qwen call taking 32 seconds. The earlier saved lesson took about 120 seconds in two calls. This is a single-module comparison, and CPU load varied. The new answer included a standard complexity statement that the extracted slides do not explicitly give. The PDF preview endpoint took about 10 ms through the frontend on 127.0.0.1:5173 on this machine.

For a local Qwen3 4B CPU check, the runtimes module on page 71 of DAA Unit 1 generated in about 87 seconds for Easy, 83 seconds for Intermediate, and 85 seconds for Expert. These timings include waiting for the result through a one-second poll. Cached API calls took 10–17 ms. The three answers cited page 71 and reproduced the runtime classes and examples they selected. Expert identified the source's lack of derivations and added a labeled practice question. Direct review also found imprecise wording about pair counts in the Easy analogy and growth in Intermediate. The checks validate cited passage IDs and their source pages. Generated explanations still require factual review. The Expert plan covered all 113 chunks across 14 modules without exceeding the input budget on this PDF. Only the runtimes module was generated live for this check.

## PDF tutor

AI Tutor answers from the selected PDF using local Qwen. Ask for explanations, comparisons, summaries, worked examples or quizzes. Answers are concise by default and expand when more detail is requested. New examples are labelled as illustrations based on PDF concepts. Unsupported questions are identified.

The last three conversation turns help resolve follow-ups. Cited passages are retrieved again from the PDF. Overview requests sample across the document, so summaries of large PDFs may be partial. Conversation state clears when you leave the tutor or refresh.

The chat API accepts history with up to three question, answer and source_ids entries. Web search has been removed.

The frontend uses /chat/stream. It shows retrieved passages immediately, followed by answer text as it is generated. This endpoint sends newline-delimited JSON events named sources, answer and done. A final done event validates citations. Separate model thinking output is ignored. Streaming uses one model call and reports failures without silently retrying.

Ordinary questions retrieve the configured Top-K plus nearby context. Detailed questions request a larger context. The last two answers are shortened when included as conversation context. Successful answers are cached in memory for up to 32 distinct requests, scoped to the document version, question, history and model configuration. Query embeddings are also cached. A restart clears these caches. The model stays loaded for 15 minutes after use.

CPU generation still takes time. Streaming shows progress and concise defaults reduce output work. Repeated identical requests with the same history can return the cached answer without another generation call.

## Windows PowerShell

Use 64-bit Python 3.12, Node 22.12+ or Node 24, and a recent Windows installation. Run commands from the project root. The initial setup needs internet and several GB of disk space for CPU inference dependencies and the model cache.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-lock.txt
npm.cmd ci
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

If the Windows launcher fails, replace the first line with the following command when using Python Install Manager.

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.12-64\python.exe" -m venv .venv
```

### Local generation with Ollama

Install [Ollama for Windows](https://docs.ollama.com/windows) or run the following command. Open a new PowerShell terminal after installation.

```powershell
winget install --id Ollama.Ollama --exact
```

Launch Ollama from the Start menu. If the background service is unavailable, run `ollama serve` in a separate terminal. Only one instance should listen on port 11434. Download the [default Qwen3 8B model](https://ollama.com/library/qwen3:8b) once (about 5.2 GB).

```powershell
ollama pull qwen3:8b
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/version
```

The defaults in `.env.example` are

```dotenv
OLLAMA_MODEL=qwen3:8b
OLLAMA_NUM_CTX=8192
OLLAMA_TIMEOUT_SECONDS=300
```

For lower memory usage, run `ollama pull qwen3:4b` and set `OLLAMA_MODEL=qwen3:4b` in `.env`. Restart FastAPI after changes. Local inference uses the HTTP client in requirements.txt. No API credentials or additional Python SDK are needed.

On an 8 GB CPU-only PC, start with `qwen3:4b` and `OLLAMA_TIMEOUT_SECONDS=900`. The timeout applies per generation request. The upload path does not run Qwen. For AI expansion, keep the Knowledge view open until the selected topics finish.

The backend calls [Ollama chat](https://docs.ollama.com/api/chat) on 127.0.0.1 with thinking and input truncation disabled. Tutor responses stream to the browser. It sends the Pydantic schema as the JSON format and validates the result. If context is insufficient, increase OLLAMA_NUM_CTX up to 32768 if memory permits. For slow CPU generation, increase the read timeout or use the smaller model. If generation fails, check `ollama list` and the Ollama service, then retry **Expand with Qwen**. Completed AI topics are saved after each request. If Ollama is busy or unavailable, chat shows the retrieved excerpts with a notice.

### Start the application

Run the backend in one PowerShell terminal. The first command downloads the tokenizer and ONNX weights for sentence-transformers/all-MiniLM-L6-v2 into the Hugging Face cache. ONNX Runtime runs inference on the CPU with attention-mask mean pooling, normalized 384-dimensional embeddings and a 256-token limit. The same encoder serves splitting, indexing and search.

```powershell
.\.venv\Scripts\python.exe -c "from pipeline import encoder; print(encoder().max_seq_length)"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Run the frontend in another terminal from the same project directory.

```powershell
npm.cmd run dev
```

Open [the dashboard](http://localhost:5173) or use the URL printed by Vite. [Swagger UI](http://127.0.0.1:8000/docs) documents the API. Vite proxies /api to port 8000. Use one backend worker and keep both services local. There is no authentication. The production frontend build goes to web/dist and needs a same-origin /api proxy when served separately.

## Workflow and data

- Upload a text PDF up to 25 MB. The API returns a UUID and runs jobs sequentially. The browser polls GET /api/documents. Percentages show processing stages and batch completion.
- PyMuPDF stores original page text separately. Reading-order extraction uses PDF bookmarks, heading size and section keywords. Short page sections stay intact. Longer sections use LangChain SemanticChunker within a page, then boundary-aware token windows. The shared CPU MiniLM tokenizer limits final chunks, including special tokens. IDs are scoped to the document. Page 1 is the first PDF page, regardless of printed numbering.
- Each document has a Chroma cosine collection. The persisted BM25 postings in keywords.json map normalized terms to chunk positions and frequencies. Text, repeated keywords, acronyms, section headings and module titles contribute. Technical names such as SHA-256, TCP/IP and C++ remain searchable as whole terms. BM25 uses positive IDF, k1=1.5 and b=0.75. RRF sums 1/(60 + rank) across up to 20 candidates per method. Scores across methods have different meanings.
- AI Tutor uses the last three turns for follow-ups and retrieves PDF passages for local Qwen. Expand answer sources to inspect excerpts. Unknown reference IDs are rejected and page labels come from local metadata. Verify claims against the PDF because valid IDs alone cannot establish factual correctness.
- After indexing, every section is available as source notes in Knowledge. Related headings share modules and repeated examples appear under their parent topic. Maximum module counts for 1-5, 6-10, 11-20, 21-50, 51-100 and 101+ pages are 3, 5, 8, 12, 20 and 30 respectively. Module limits never truncate chunks. Each topic contains up to six chunks for local generation. The downloadable JSON marks unexpanded source excerpts with generated=false. Source subtopics retain the underlying text. After expansion source_chunk_ids retains the complete input while chunk_ids identifies the evidence cited by Qwen.
- Choose **Expand with Qwen** for one topic, or **Expand all** for the remaining topics. The latter processes one topic at a time and can take hours on a CPU. Stop after a topic or leave the view to pause. An in-flight request can still finish. Reopen the view to resume. Only one local generation runs at a time. Source notes remain available on failure. Pydantic validates output before replacing each topic and page numbers come from cited chunks.
- Indexed documents remain searchable while Ollama is offline. For a failed extraction or interrupted indexing job, delete and re-upload after fixing the cause. With the model cached, set `$env:HF_HUB_OFFLINE="1"` before starting the backend for offline local search.
- Files under data/<uuid>/ include source.pdf, original.json, chunks.json, meta.json, keywords.json and knowledge.json. Vectors live under data/vectors. Delete removes the document directory and its collection. The app keeps conversation history only in React state until you switch views or documents.
- Document text and questions stay on the machine. Local storage is unencrypted. Use trusted files. Scans, encrypted files, complex tables, formulas and multi-column layouts can require manual review. Heading detection is heuristic.

## Retrieval modes and evaluation

POST a JSON body such as {"question":"What is recursion?", "mode":"keyword", "k":2} to /api/documents/{id}/search or /api/documents/{id}/chat. Modes are keyword, semantic, hybrid and all. The search API defaults to all. Retrieval Explorer requests hybrid results and displays one ranked list. Chat uses hybrid for all or omitted mode. Chat can add up to two neighboring chunks from the same module to support short excerpts and split explanations. Their page and chunk IDs remain separate.

The local benchmark contains 40 source-checked questions for DAA - Unit 1.pdf, split evenly between tuning and held-out evaluation. Open **Evaluation** in the app to compare metrics and export JSON or CSV. See [evaluation results and reproduction commands](evaluation/RESULTS.md).

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$env:REAL_MODEL="1"
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:REAL_MODEL
npm.cmd run build
node smoke.mjs
```

Default tests simulate Ollama responses and use real PDF extraction, semantic splitting, Chroma and BM25. REAL_MODEL exercises MiniLM and token limits. The Edge smoke test needs cached MiniLM and free ports 8019 and 5189. It uses temporary storage and simulates successful AI responses while testing expansion and download.

To test both structured notes and cited answers against the actual local model using a short synthetic excerpt, run

```powershell
$env:LIVE_OLLAMA="1"
.\.venv\Scripts\python.exe -m pytest -q -k live_ollama
Remove-Item Env:LIVE_OLLAMA
```
