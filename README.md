# AI Tutor – Structured Knowledge Engine

A single-user local study dashboard for text-based academic PDFs. The implementation follows three stages.

1. Extract pages and headings, split passages, then index them for local search.
2. Expose progress, grounded Q&A and reusable validated JSON through FastAPI.
3. Connect the React dashboard and exercise the API and browser workflow.

## Adaptive learning

Select a PDF under **Knowledge** in the sidebar, then select a module on the right. The **Easy** lesson opens automatically. Select **Intermediate** or **Expert** to open that lesson. Each tab displays saved content or starts generating it when needed. The app keeps the same topic order across the three levels. Use **All modules** to return to the selected PDF’s module list. Retrieval Explorer and Evaluation are available under the Dashboard's document tools.

Easy chooses introductory passages within each topic and prompts for simple definitions, explanations and clearly labeled analogies. Intermediate uses a broader set of technical passages and requests PDF-supported formulas, algorithms and examples. Both rank the passages already assigned to the topic, avoiding additional search calls. Expert walks the module's source sections in document order, including sections that a top-K search would miss. It sends bounded batches to the same Qwen model and publishes each completed section. Generated illustrations, supplementary explanations and practice questions are displayed separately from cited PDF text. Expand **PDF sources** to see the evidence and open its original pages.

Generation runs locally in a background queue. Selecting a mode gives it priority after the current section finishes. Background mode preloading prepares only one section, then pauses until that mode is selected. Cached lessons reopen without a model call. The disk cache is scoped to the document, module, learning level, and version of the source index and model configuration. Changing levels leaves any running lesson in the queue, and **Resume lesson** reuses completed sections after an interruption. Expert can take longer because it processes every source section. Text extraction may only capture a title for image-based pages. In those cases, open the PDF source to inspect the diagram.

The module displays labeled PDF excerpts while a new lesson is being prepared. Requested levels take turns between generated sections. Expert groups adjacent passages from the same topic into bounded batches. On DAA Unit 1, the new plan covers all 113 indexed chunks in 41 batches, down from 94. Sections containing only headings can point directly to the original PDF page without calling Qwen.

The preview also changes with the level. Easy highlights an introductory passage, Intermediate selects a technical excerpt, and Expert lists source sections for analysis. Generated lessons contain a dedicated **Key idea**, **Method or worked detail**, or **Technical analysis** field. Visual sections with only headings or numeric traces open the original PDF image and provide a level-specific study activity without a model call. The lesson format changed, so older saved explanations are regenerated when opened.

With the newer format, the three Selection Sort activities became available in 0.93, 0.15 and 0.02 seconds through the frontend API. The text-based runtimes module took about 55, 68 and 71 seconds for Easy, Intermediate and Expert respectively, compared with 87, 83 and 85 seconds in the earlier run. All three text lessons cited page 71 and produced different teaching details. Expert correctly identified missing derivations, but its wording about the scope of quadratic complexity was imprecise. These are single-module measurements on this device. CPU load and model warm-up affect the times.

In a follow-up latency check, the Selection Sort Expert section processed pages 20 and 21 in one Qwen call taking 32 seconds. The earlier saved lesson took about 120 seconds in two calls. This is a single-module comparison, and CPU load varied. The new answer included a standard complexity statement that the extracted slides do not explicitly give. The PDF preview endpoint took about 10 ms through the frontend on 127.0.0.1:5173 on this machine.

For a local Qwen3 4B CPU check, the runtimes module on page 71 of DAA Unit 1 generated in about 87 seconds for Easy, 83 seconds for Intermediate, and 85 seconds for Expert. These timings include waiting for the result through a one-second poll. Cached API calls took 10–17 ms. The three answers cited page 71 and reproduced the runtime classes and examples they selected. Expert identified the source's lack of derivations and added a labeled practice question. Direct review also found imprecise wording about pair counts in the Easy analogy and growth in Intermediate. The checks validate cited passage IDs and their source pages. Generated explanations still require factual review. The Expert plan covered all 113 chunks across 14 modules without exceeding the input budget on this PDF. Only the runtimes module was generated live for this check.

## PDF tutor

AI Tutor answers from the selected PDF using local Qwen. Ask for explanations, comparisons, summaries, worked examples or quizzes. Answers are concise by default and expand when more detail is requested. New examples are labelled as illustrations based on PDF concepts. Unsupported questions are identified.

The last three conversation turns help resolve follow-ups. Cited passages are retrieved again from the PDF. Overview requests sample across the document, so summaries of large PDFs may be partial. Conversation state clears when you leave the tutor or refresh.

The chat API accepts history with up to three question, answer and source_ids entries. Chat answers use PDF evidence. Optional web supplements are available through the learning modes’ **More Information** button.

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
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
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
- After indexing, every section is available as source notes in Knowledge. Related headings share modules and repeated examples appear under their parent topic. Maximum module counts for 1-5, 6-10, 11-20, 21-50, 51-100 and 101+ pages are 3, 5, 8, 12, 20 and 30 respectively. Module limits never truncate chunks. Each topic contains up to six chunks for local generation. Lessons generate one section at a time; only the selected level starts generation. Switching levels pauses the previous lesson after its in-flight section; saved sections resume when reopened. Initial PDF explanations prioritize all necessary definitions, steps, formulas, conditions and citations. There are no numeric word targets. **More detail** adds optional depth; essential information belongs in the first answer. Both views cover the assigned PDF sources, and the initial lesson remains available while detail generates. The downloadable JSON marks unexpanded source excerpts with generated=false. Source subtopics retain the underlying text. After expansion source_chunk_ids retains the complete input while chunk_ids identifies the evidence cited by Qwen.
- Choose **Expand with Qwen** for one topic, or **Expand all** for the remaining topics. The latter processes one topic at a time and can take hours on a CPU. Stop after a topic or leave the view to pause. An in-flight request can still finish. Reopen the view to resume. Only one local generation runs at a time. Source notes remain available on failure. Pydantic validates output before replacing each topic and page numbers come from cited chunks.
- Indexed documents remain searchable while Ollama is offline. For a failed extraction or interrupted indexing job, delete and re-upload after fixing the cause. With the model cached, set `$env:HF_HUB_OFFLINE="1"` before starting the backend for offline local search.
- Files under data/<uuid>/ include source.pdf, original.json, chunks.json, meta.json, keywords.json and knowledge.json. Vectors live under data/vectors. Delete removes its active vector collection and moves the full document directory to data/history/<uuid>/. The History page retains the original PDF for reopening, including after a restart. PDFs permanently removed before this feature cannot be recovered by it. The app keeps conversation history only in React state until you switch views or documents.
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

## Optional Tavily web learning

PDF-grounded Easy, Intermediate and Expert lessons remain the default. **More Information** starts an optional Tavily Search request and a separate local Qwen3 supplement containing a topic explanation, a familiar everyday example, and a practical real-world example. Merely opening a module or changing modes never starts a web search. The interface shows only the requested explanation and examples. Source links, supporting quotations, retrieval details and timing panels are hidden; evidence validation remains internal.

Set `TAVILY_API_KEY` in the backend `.env` file. The file is ignored by git and should be readable only by its owner. `.env.example` contains an empty placeholder. Never use a `VITE_` prefix or place the key in frontend code. Only the backend sends it, in the Authorization header to the fixed `https://api.tavily.com/search` endpoint. The API key is never placed in search queries, model prompts, logs, citations or evaluation reports. A missing or rejected key leaves the PDF functionality available.

The implementation uses the existing `httpx` dependency. Tavily Search is the sole web retrieval provider. The backend requests cleaned text through Search and never fetches result webpages itself. Source URLs are checked for supported schemes, credentials, unsafe ports, control characters, private IP literals and local hostname forms before becoming citations. HTTPS verification is enabled and Tavily API redirects are rejected. Remote content is treated as untrusted data.

Each module uses one focused, context-aware query derived from its title, parent subject, topic labels and PDF technical terminology. The query is shared across learning levels and does not add generic search phrases that can dilute a narrow topic. Tavily receives domain preferences for educational, academic and official sites. Local domain checks, BM25 and the existing MiniLM encoder filter and rank the returned content. A source must still pass the semantic relevance threshold, but only one shared query term is required by default to avoid rejecting relevant pages that use different wording. Qwen3 receives bounded PDF context and up to two validated source passages. All three levels include the topic explanation and both examples; Easy uses plain language, Intermediate emphasizes mechanisms and practical applications, and Expert adds technical precision where the evidence supports it.

Search uses explicit `basic` depth, disables automatic parameter selection and Tavily-generated answers, and requests at most six results by default. No separate extraction endpoint or extra model is used. One optional web job runs at a time. Concurrent requests queue automatically and duplicate requests share the same job. Waiting for model availability is cancellable and has no 15-second rejection deadline. The generation timeout starts after the model lock is acquired. PDF and supplement generation share the existing bounded lesson queue. They cap context at 4096 tokens, disable thinking, and use two CPU threads by default on the dual-core i3. Configurable output ceilings are Easy 350, Intermediate 650 and Expert 1000 tokens; concise prompts avoid treating these ceilings as output targets. If a structured response hits its initial allowance, the backend retries with a larger allowance under the same deadline, keeping the full JSON schema and checking actual available context. One shared cache entry serves all learning modes for the same module context. **Regenerate** refreshes the local Qwen explanation while reusing valid cached evidence, which avoids another Tavily request. Expired or rejected evidence triggers a new search. Successful explanations are cached separately per module and learning mode. Successful evidence and supplements persist in bounded TTL caches under data/web_cache, surviving backend restarts. PDF sections persist under each document’s lessons directory. Keys include document content, module, mode, prompt revision and generation settings; evidence keys exclude the mode so all levels can reuse one Tavily search. Invalid or expired cache entries are discarded. Cached results record whether evidence was reused and report Tavily credit usage when supplied by the API.

Quota exhaustion, invalid credentials, timeouts, network failures, empty results and relevance failures produce explicit messages without replacing the PDF lesson. Authentication and quota errors are never retried automatically. Transient service errors and connection failures use exponential backoff with jitter and at most three retries within the retrieval deadline. `Retry-After` is respected. An ambiguous read timeout is left for a manual retry because the server may already have consumed a credit. Failed drafts retain only a short retry cooldown and never enter the successful-result cache.

Citation IDs are constrained to supplied evidence by the output schema. The backend copies supporting quotations from the actual evidence. Generic, empty or weakly supported text is rejected. Known Union-Find performance errors can use verified clarifications when the supplied source contains the required conditions and bound. Otherwise a bounded correction attempt is allowed, and an invalid result is discarded. These checks establish provenance and catch known mistakes. They are not a comprehensive factual-entailment guarantee.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `TAVILY_API_KEY` | empty | Backend-only Tavily credential |
| `TAVILY_TIMEOUT_SECONDS` | `10` | 1–30 seconds per request |
| `TAVILY_MAX_RESULTS` | `6` | 2–8 results per search |
| `TAVILY_MIN_SCORE` | `0.3` | Minimum provider relevance score |
| `WEB_ENABLED` | `1` | Set `0` to disable web supplements |
| `WEB_RETRIEVAL_TIMEOUT` | `30` | 5–90 seconds, including retries |
| `WEB_GENERATION_TIMEOUT` | `90` | 5–300 seconds, including any correction |
| `WEB_REQUEST_INTERVAL` | `3` | Minimum spacing between queued web jobs starting |
| `WEB_SEARCH_CACHE_TTL` | `3600` | Shared evidence lifetime, 30–86400 seconds |
| `WEB_EXPLANATION_CACHE_TTL` | `86400` | Per-mode explanation lifetime, 30–604800 seconds |
| `WEB_MIN_SIMILARITY` | `0.38` | Minimum MiniLM source relevance |
| `WEB_MIN_KEYWORD_OVERLAP` | `1` | Minimum shared query terms before semantic relevance validation |
| `WEB_MIN_SUPPORT_SIMILARITY` | `0.35` | Minimum explanation-to-evidence similarity |

Run `.venv/bin/python -m pytest test_web_learning.py test_app.py test_evaluation.py -q` and `npm run build` for offline regression checks. Provider tests use mocked Tavily responses, so they consume no credits. With the backend, frontend, key and local Qwen running, `.venv/bin/python evaluation/web_rag_check.py` checks **Performance of Find Algorithm** through the frontend proxy in all three modes. A successful run normally requires one basic search because evidence is reused across modes. It writes separate latency, citation and relevance results to `evaluation/web_rag_latest.json`.

Tavily documents the [Search parameters](https://docs.tavily.com/documentation/api-reference/endpoint/search) and [credit costs](https://docs.tavily.com/documentation/api-credits). A basic Search request uses one credit. Network errors can make final usage uncertain, so the application does not promise an exact charge count after interrupted requests.

Live verification of **Performance of Find Algorithm** passed in Easy, Intermediate and Expert through the frontend proxy. Tavily reported **one credit total** for the first basic search. Intermediate and Expert reused that evidence with zero additional search credits. Total client times were 29.04, 19.64 and 28.80 seconds respectively, with generation running locally. [The verification report](evaluation/web_rag_latest.json) records source relevance, exact citation checks, evidence reuse, usage and separate latency measurements. Offline validation passed 123 tests with six opt-in tests skipped. The frontend build and dependency checks passed.

PDF and supplement progress is streamed from Ollama and delivered through existing FastAPI NDJSON endpoints at `lessons/{level}/stream` and `web/{level}/stream`. Drafts are marked as pending validation; citations and success are published only after complete output validation. Disconnecting a progress stream does not duplicate generation. API timings report time to first token/text, queue wait and completion; memory fields report backend process RSS, not total system memory. Model residency is controlled by `OLLAMA_KEEP_ALIVE` (default `15m`). `OLLAMA_NUM_THREADS`, `GENERATION_QUEUE_SIZE`, `OLLAMA_MAX_CONTINUATIONS` and `LESSON_EASY_TOKENS` / `LESSON_INTERMEDIATE_TOKENS` / `LESSON_EXPERT_TOKENS` are configurable in the backend environment.

Learning modes prioritize complete explanations with clear, non-repetitive wording. **More detail** uses the same endpoints with `?expanded=true`, including NDJSON progress endpoints. Initial and expanded explanations have distinct persistent cache keys and files; existing valid expanded caches can satisfy a first request without generation. Supplement detail reuses the same Tavily evidence, and a detail failure preserves the initial result. No detailed content is generated in the background. Web supplements have no numeric word counts or one-sentence restrictions. Necessary information must be included immediately. Token allowances remain configurable per-call resource safeguards; incomplete structured output triggers an automatic larger-allowance retry within the context and deadline, or reports an explicit error instead of caching a cut-off answer as complete. The 24000-character section check is a resource guard, not a teaching-length target.

Streaming requests put unchanged PDF/web evidence before learning-level instructions so Ollama can reuse processed prompt tokens across mode switches. All excerpts and citation keys are retained. Search-evidence cache revisions are independent of explanation revisions, so changing model prompts does not trigger another Tavily search. The existing single generation queue, request deduplication, shared MiniLM resource and PDF-only fallback remain in place.

Run `.venv/bin/python -m evaluation.prefix_latency_check --rounds 1` to reproduce the same-answer prompt-reuse check on local Ollama. It makes no Tavily calls and retains the same complete answer and token allowance across both layouts. Earlier measurements in `evaluation/latency_followup.md` used a short-answer configuration that has been superseded; they do not describe the current completeness-first behavior.

Ollama restarts its JSON grammar on each request. Token-boundary recovery therefore regenerates the full validated object with a larger allowance instead of appending a second JSON object to an unfinished prefix. The retry is bounded by `OLLAMA_MAX_CONTINUATIONS`, the original generation deadline and the model’s available context. This extra work is used only after a genuine token-boundary stop; successful complete responses need no retry. Metrics include all attempted output tokens and generation time.

PDF length-limit recovery is automatic. A section that cannot finish is split into smaller teaching sections while retaining all source text and citation IDs. Only unfinished work is queued; completed sections stay cached. The recovery plan is persisted and checked against the unchanged PDF so interruption recovery resumes at the correct section. Previously saved length failures are recognized on the next lesson request and skip the already-failed 350/700-token attempts. Subdivision depth, model context, queue size and timeouts remain bounded; this does not introduce word-count limits or cache incomplete drafts as successful lessons. The learning panel shows “Completing the explanation automatically…” during recovery.

Repeated model prose is detected independently of answer length. When the model loops, or a smallest recovery section cannot finish in the available context, the lesson preserves the complete supplied PDF text and its original citation IDs as a fallback. Unique long explanations are not rejected for length. Temporary progress-stream failures reconnect with bounded backoff and share the existing job; saved completed work is retained. See `evaluation/lesson_recovery_report.md` for the actual failed-lesson recovery and latency measurements.
# Text, Audio and Presentation learning

Knowledge now contains three views of the same PDF library. Choose a PDF and
module on the right, then Easy, Intermediate or Expert. Switching format keeps
the module, difficulty and More Detail selection. Audio reads the saved lesson;
presentations are silent. Neither format searches the web or creates another
embedding index. Existing More Information remains separate.

## Offline voices

Install backend dependencies with the project's virtual environment:

```bash
# Ubuntu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/setup_voices.py en te hi
```

```powershell
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\setup_voices.py en te hi
```

Voice setup needs internet once. It installs the Indian English
`en_IN-navgurukul`, Telugu `te_IN-maya-medium` and Hindi
`hi_IN-rohan-medium` ONNX/config files under `data/voices`, with model cards and
local SHA256 checksums. Piper is GPL-3.0; each voice has its own license in its
model card (Indian English: the publisher declares AGPL-3.0; Hindi/Telugu: linked IITM IndicTTS terms).
The English voice is the community
[NavGurukul Indian English Piper model](https://huggingface.co/navgurukul-ai-labs/text-to-speech-en-IN-piper),
installed at pinned revision `a4ff93ef95684b5dafc3800b99fb78a6b4c30235` with
verified SHA256 checksums. `en_IN-navgurukul` is its local filename alias.
Retain these cards/attributions with redistributed voices and review their terms
for your intended use. Voice downloads are never triggered by a lesson request.
Change voice paths/names and CPU threads using the `PIPER_*` settings in
`.env.example`. Piper 1.9 uses the `piper_tts` Python package and bundles eSpeak
data; no GPU, forced alignment or training extras are used.
English narration defaults to the Indian accent. Set
`PIPER_VOICE_EN=en_IN-navgurukul` in the backend `.env` and use speaker ID `0`.
Changing the voice invalidates only derived audio; saved text and slides remain
available. Older recordings are retained, and new audio uses the selected voice.

Select English, Telugu or Hindi in Audio. English reads the saved lesson directly,
preserving every sentence and its order without another Qwen call. With
`AUDIO_TRANSLATION_BACKEND=indictrans`, Hindi and
Telugu translate the selected cached PDF lesson directly using the approved
local CPU translator, then synthesize with the verified language-specific Piper
voice. Native audio makes no extra Qwen calls. The selected difficulty and its
examples come from that saved lesson; this path does not invent additional
content. Formulas, numbers and technical anchors are protected, and script
language, source IDs and repetition are validated before caching or synthesis.
Long inputs are split without truncating source information. Invalid output
stops preparation with a retryable error; no replacement language is played.
Scripts and WAVs are cached separately. Playback starts when a sufficiently long
first clip is ready, while subsequent sentences continue preparing. Short clips
retain a buffer to reduce pauses. Human review remains necessary for specialized
terminology, mixed-language pronunciation and factual errors in the source lesson.
Audio preparation removes display markup (headings, bullets, emphasis, link
destinations and code fences) while retaining readable labels, code and formulas.
Generated formatting is normalized before validation; internal reasoning and
unresolved model placeholders remain rejected.

Piper is selected only after installed voice/configuration checks and a real
nonempty WAV synthesis probe (once per voice/configuration per process). No
voice is downloaded during a request. Only one voice session stays loaded.
Scripts and audio are persistently cached by document, module, difficulty,
language, content/version, script settings and voice identity. Old translated
audio is invalidated independently of Text and Slides. Completed narration
segments are reused after interruption, including scripts saved before a TTS
failure. The audio-first interface keeps its transcript collapsed until opened;
it displays the actual selected-language narration with segment highlighting.
The downloaded spoken transcript matches this narration. A segment can contain
multiple spoken sentences; its highlight covers that whole timed segment.

Audio supports native play/pause, volume and sentence seeking, lesson-position
seeking, replay, speed changes and adjacent modules. The first prepared sentence
starts reading automatically while later sentences are generated. A second
native player preloads the next sentence for a quick handoff; only the current
player is visible. A short look-ahead reserve reduces stop-start playback; a
short completed section is still allowed to start without waiting for all text.
Explicit Start reading can start the available sentence immediately. Piper adds
no artificial sentence-silence padding. The audio-only cache revision changes
for script/configuration changes; saved Text and Slides remain available.
If generation falls behind, playback buffers and resumes
automatically. Pause reading also works during buffering and prevents unwanted
resumes; it does not stop audio preparation. Browsers that block autoplay show
a Start reading button. Changing module, level, language or
format stops previous playback and pauses preparation at a sentence boundary.
Reopening resumes completed work rather than starting over. Missing voices or
failed narration scripts show a retryable error without changing the Text lesson.

The Audio transcript uses compact flowing text with sentence highlighting and
click/keyboard seeking. PDF/page labels and source links are omitted from this
view; provenance stays in backend artifacts and slide references. Downloaded
audio transcripts use single-spaced text rather than blank lines per sentence.

Presentations paginate all saved lesson content, retaining formulas/code as text.
Related key ideas, explanations and examples share slide space; short leftover
content is merged or rebalanced instead of creating a slide for a single line.
Only the presentation cache is versioned for this layout change; saved text and
audio are reused. Click the preview to open a wider, centred reading view;
choose **Slide presentation** above the slides to enter fullscreen. Where the browser blocks native fullscreen, the
viewer still fills the browser viewport. Its visible content is the
concise concept cards and source-matched PDF figures or explanatory diagrams, with previous/next arrows and just the page number centred at
the bottom. Arrow keys navigate; Escape, the close button or the backdrop closes
the presentation view. Navigation uses the saved deck and never requests Qwen.
Source references remain in saved metadata and exported speaker notes. No slide
audio is generated.
Both views use a teal-and-cream theme, clear title hierarchy, opening-text
highlights, readable code/formula styling and compact arrow navigation. The
PowerPoint export uses matching colours, typography and formatted emphasis.

Completed modules offer WAV/spoken transcript downloads, PowerPoint downloads
(with visual concept cards, illustrations, centred page numbers and full explanations in speaker notes), and a ZIP of materials for
the selected format. Exports make no model calls. WAV is the initial audio
format; FFmpeg, MP3 and video export are not required.

## Media storage and scheduling

Artifacts live in `data/<document>/media/<content-hash>/`. Keys include actual
saved lesson text, PDF version, module, level, depth and processing revision;
audio also includes language, generation configuration and voice-file identity.
An active audio stream keeps its artifact ID while validated sections are
appended. A small per-configuration index and ordered section hashes validate
that the earlier content is unchanged. Replacing an earlier section creates a
new artifact; existing complete lesson/audio caches remain reusable. Only a
complete source lesson can produce a complete WAV/transcript/ZIP download.
Only the selected view is prepared. Existing text generation, audio processing
and chat share the bounded lesson executor and inference lock, with one local
neural operation at a time. Slides format validated saved text directly, outside
the neural queue, so an occupied model cannot delay a cached lesson's deck.
Interrupted jobs resume when selected again.
Deleting a PDF archives its whole directory, including saved lessons/media;
History continues to reopen the full original PDF. The cross beside an archived PDF in the History list permanently removes it and its saved lessons/audio/slides after confirmation; this cannot be undone. Choose **Restore PDF** in History to return it to the active library with its saved lessons, audio, slides and progress. Its search index is rebuilt in the background from saved chunks; no lesson regeneration is required. If the same PDF has already been uploaded again, restoration reports the duplicate and keeps the archived copy intact.

New JSON endpoints beneath `/api/documents/{doc}/modules/{module}`:

- `GET/POST /media/{audio|slides}/{easy|intermediate|expert}`: inspect/prepare,
  with `expanded` and audio `language=en|te|hi` query parameters.
- `POST /media/{kind}/{level}/pause`: cooperative preparation pause.
- `GET /api/documents/{doc}/media/{artifact}/{filename}`: immutable WAV chunks,
  completed audio, and cached PPTX/transcript/ZIP exports. WAV supports HTTP Range.

GET status never starts generation. POST returns preparation state immediately;
clients poll status and request the derivative once its prerequisite lesson is
ready. Manifests expose progress, processing time, first-audio preparation time,
cache-hit time and backend RSS; queue time, script time and synthesis time are measured
separately from inference. A prepared-content target of two seconds does not
describe fresh narration generation or whole-module synthesis.

Fresh Audio starts as soon as the first validated text section is saved. The
worker prepares speech for available sections before the next text section;
the browser reads that buffered audio while Qwen generates subsequent text.
Later sections append to the same player without repeating earlier audio.
If reading catches up, it waits and resumes automatically when another section
arrives. Paused reading stays paused. Slides continue to use the full saved
lesson. The interface shows completed text sections separately from prepared
audio sentences. Audio readiness is polled every 200 ms. No unvalidated draft
text is read, and no lesson content is shortened to make audio start sooner.

Checks (use the corresponding Windows Python path there):

```bash
.venv/bin/python -m pytest -q test_media.py test_app.py test_latency.py test_web_learning.py
npm run build
# Requires installed Piper English voice and a Playwright Chromium binary:
node node_modules/playwright-core/cli.js install chromium
node smoke_media.mjs
# Real local multilingual Qwen/Piper measurements:
.venv/bin/python evaluation/multilingual_audio_check.py
```

The browser test uses deterministic Qwen fixtures, real local English Piper
audio and an isolated temporary PDF library. It does not establish multilingual semantic or pronunciation
accuracy. `TUTOR_PYTHON` and `TUTOR_BROWSER` can override executables.

Slides use up to four concept cards with PDF figure crops when relevant, or source-grounded concept/process diagrams. Original explanations stay in speaker notes. Missing-image placeholders are skipped. This formatting runs locally without another model generation or web request.

Knowledge has one sidebar dropdown with Text, Audio and Slide presentations as format buttons. Select PDFs from the Dashboard; PDF names are not listed in the sidebar. Archived PDFs and their restore/delete actions remain on the History page. Its main view lists every module for the selected PDF. Opening a PDF from the dashboard defaults to Text; choosing a sidebar format applies to the current module and subsequent module selections. Format buttons have no nested document/module dropdowns.


### Audio script and waveform caches

Validated narration batches are also stored under each PDF's `media/scripts/`,
independently of voice files. Keys include document, module, difficulty, language,
source version/text and generation settings. Changing a voice prepares its new
WAVs while reusing matching scripts. Valid old artifact-local scripts are still
read and migrated when preparation resumes; existing ready recordings are not
invalidated. This is a cache improvement, not a claim that previously generated
Hindi/Telugu scripts have passed bilingual factual review.

A separate `media/speech/` cache keys WAVs by actual normalized spoken text,
language and voice identity (including voice files, speaker and synthesis
revision). Completed WAVs use hard links where supported, with copies as the
fallback. Missing clips can be repaired without calling Qwen or Piper again;
invalid WAVs are resynthesized. PDF archival/restoration includes both caches,
and permanent History deletion removes them with that PDF.

### Offline audio translation

The approved `ai4bharat/indictrans2-en-indic-dist-200M` CPU backend has been
installed and tested locally for Hindi and Telugu. To reproduce on another machine,
accept access to that repository, authenticate locally, and run:

```bash
.venv/bin/hf auth login
.venv/bin/python scripts/setup_audio_translator.py --check
.venv/bin/python scripts/setup_audio_translator.py --download
.venv/bin/python -m pip install -r requirements-audio-translation.txt
```

Set `AUDIO_TRANSLATION_BACKEND=indictrans` in the backend `.env` and restart the
backend. The repository default remains `qwen` for machines without these optional
assets. Never put tokens in chat or source control. The setup utility pins revision
`2cfd0a20057756d756bf3e53528f492afc52f91a`, downloads one weight format, and writes
checksums. Runtime verifies the local model files before loading reviewed model
code; it does not download models or require a network connection. Setup alone
does not enable the backend. `AUDIO_TRANSLATOR_*` settings control CPU threads,
beam count, timeout and local model directory. English and slide caches retain
their existing configuration; native cache keys include translator settings.

Actual tests used existing basic, mathematical and advanced cached content in both
languages (18 translations), installed Piper voices, and an isolated browser PDF.
Browser Hindi first playback was 10.058 s including cold loading, Telugu 4.221 s
with the translator loaded, and cached Hindi replay 0.162 s. The seven-sentence
lessons completed in 20.976 s and 14.140 s respectively; these figures exclude
initial PDF/Text generation and are not promises for arbitrary modules.
The separate translator/Piper integration process peaked at 2141.3 MiB RSS.
No native-speaker listening panel or pronunciation score is claimed.
See `evaluation/audio_cache_implementation.md` and the linked raw results for
methodology, limitations and historical Qwen failures.

```bash
.venv/bin/python evaluation/audio_cache_latency.py
.venv/bin/python evaluation/indictrans_integration_check.py
PLAYWRIGHT_BROWSERS_PATH=/tmp/tutor-browsers node smoke_translation.mjs
```
