import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  GraduationCap,
  LayoutDashboard,
  LibraryBig,
  MessagesSquare,
  ScanSearch,
  FileText,
  Layers,
  Bookmark,
  Upload,
  Trash2,
  ArrowUpRight,
  Download,
  Send,
  BookOpen,
  ChevronRight,
  ChevronDown,
  History,
  X,
} from "lucide-react";
import "./style.css";
import Evaluation from "./Evaluation";
import ModuleLesson, { ModuleList } from "./Learning";
import MediaLesson from "./MediaLesson";
import { PDFPageViewer } from "./PDFPageViewer";

const base = "/api/documents";
const tabs = ["Dashboard", "Knowledge", "AI Tutor", "Retrieval Explorer", "Evaluation", "History"];
const metrics = [FileText, Layers, Bookmark];
async function api(path = "", body, method = body ? "POST" : "GET", signal) {
  const form = body instanceof FormData;
  const response = await fetch(base + path, {
    method,
    signal,
    headers: form ? {} : { "Content-Type": "application/json" },
    body: form ? body : JSON.stringify(body),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data)
    throw Error(
      typeof data?.detail === "string"
        ? data.detail
        : "Request failed. Check FastAPI and your input.",
    );
  return data;
}

async function streamTutor(id, body, onEvent, signal) {
  const response = await fetch(base + "/" + id + "/chat/stream", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body), signal,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw Error(typeof data?.detail === "string" ? data.detail : "Could not retrieve PDF passages.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", completed = false;
  function receive(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "done") completed = true;
    onEvent(event);
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        receive(buffer.slice(0, end));
        buffer = buffer.slice(end + 1);
      }
      if (done) break;
    }
    receive(buffer);
    if (!completed) throw Error("The answer was interrupted. Please try again.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function App() {
  const [docs, setDocs] = useState(null),
    [history, setHistory] = useState([]),
    [tab, go] = useState(0),
    [id, select] = useState("");
  const [error, fail] = useState(""),
    [offline, setOffline] = useState(""),
    [pending, setPending] = useState(false);
  const [notice, setNotice] = useState("");
  const [moduleId, setModuleId] = useState("");
  const [format, setFormat] = useState("text");
  const [level, setLevel] = useState("easy");
  const [expanded, setExpanded] = useState({});
  const [knowledgeOpen, setKnowledgeOpen] = useState(false);
  const input = useRef(),
    version = useRef(0);
  async function refresh() {
    const seq = ++version.current;
    try {
      const [rows, archived] = await Promise.all([api(), api("/history")]);
      if (seq === version.current) {
        setDocs(rows);
        setHistory(archived);
        setOffline("");
      }
    } catch (e) {
      if (seq === version.current) setOffline(e.message);
    }
  }
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 2500);
    return () => clearInterval(timer);
  }, []);
  async function run(path, body, method) {
    setPending(true);
    fail("");
    setNotice("");
    try {
      const row = await api(path, body, method);
      if (row.permanent) setNotice("PDF permanently removed from History.");
      if (row.restored) setNotice("PDF restored. Saved lessons are kept; its search index is being prepared.");
      if (row.duplicate) setNotice("This PDF is already in your library. Its existing index has been reused.");
      if (row.id) {
        select(row.id);
        go(0);
      }
      await refresh();
    } catch (e) {
      fail(e.message);
    } finally {
      setPending(false);
    }
  }
  function removeHistory(doc) {
    if (pending) return;
    if (window.confirm(`Permanently delete "${doc.name}" and its saved lessons, audio and slides? This cannot be undone.`)) {
      run("/history/" + doc.id, undefined, "DELETE");
    }
  }
  function upload(file) {
    if (!file || pending) return;
    const form = new FormData();
    form.append("file", file);
    run("", form);
  }
  const list = docs || [],
    current = list.find((d) => d.id === id) || list[0];
  function openKnowledge(docId, nextModule = "", nextFormat = "text") {
    select(docId);
    setFormat(nextFormat);
    setKnowledgeOpen(true);
    setModuleId(nextModule);
    setLevel("easy");
    setExpanded({});
    go(1);
  }
  useEffect(() => {
    if (docs && id && !docs.some((doc) => doc.id === id)) {
      select(docs[0]?.id || "");
      setModuleId("");
      setLevel("easy");
      setExpanded({});
    }
  }, [docs, id]);
  const add = (
    <button
      className="primary"
      disabled={pending}
      onClick={() => input.current.click()}
    >
      <Upload size={17} />
      {pending ? "Working…" : "Upload PDF"}
    </button>
  );
  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <GraduationCap size={33} /> AI Tutor
        </div>
        <nav>
          <button className={tab === 0 ? "active" : ""} onClick={() => go(0)}>
            <LayoutDashboard size={19} /> Dashboard
          </button>
          <button className={tab === 1 ? "active" : ""}
            aria-expanded={knowledgeOpen} aria-controls="knowledge-navigation" onClick={() => {
              setKnowledgeOpen((open) => !open);
              setModuleId("");
              go(1);
            }}>
            <LibraryBig size={19} /> Knowledge
            <ChevronRight size={14} className={knowledgeOpen ? "rotate-90 ml-auto" : "ml-auto"} />
          </button>
          {knowledgeOpen && <div id="knowledge-navigation">
            <div className="knowledge-formats" role="group" aria-label="Learning format">
              {[["text", "Text"], ["audio", "Audio"], ["slides", "Slide presentations"]].map(([key, label]) => (
                <button key={key} className={tab === 1 && format === key ? "format-group active" : "format-group"}
                  aria-pressed={format === key} onClick={() => { setFormat(key); go(1); }}>
                  {label}
                </button>
              ))}
            </div>
          </div>}
          <button className={tab === 5 ? "history-nav active" : "history-nav"} onClick={() => go(5)}>
            <History size={19} /> History
          </button>
          <button className={tab === 2 ? "active" : ""} onClick={() => go(2)}>
            <MessagesSquare size={19} /> AI Tutor
          </button>
        </nav>
        <small className="mt-auto">Structured Knowledge Engine</small>
      </aside>
      <main>
        <header>
          <div>
            <small>STUDY WORKSPACE</small>
            <h1>{tabs[tab]}</h1>
          </div>
          {add}
        </header>
        <input
          hidden
          type="file"
          accept=".pdf"
          ref={input}
          onChange={(e) => {
            upload(e.target.files[0]);
            e.target.value = "";
          }}
        />
        {(error || offline) && <p role="alert">{error || offline}</p>}
        {notice && <p role="status">{notice}</p>}
        {!docs && !offline ? (
          <p>Loading library…</p>
        ) : tab === 5 ? (
          <>
            <h2 className="mt-9 mb-4">Archived PDFs</h2>
            {!history.length ? (
              <article className="empty">
                <History />
                PDFs you delete from the library will appear here.
              </article>
            ) : history.map((doc) => (
              <article key={doc.id} className="row history-row">
                <FileText className="text-teal-700 shrink-0" />
                <div className="flex-1 min-w-0">
                  <b>{doc.name}</b>
                  <small>
                    {doc.pages} pages · Archived {new Date(doc.deleted_at * 1000).toLocaleDateString()}
                  </small>
                </div>
                <button
                  className="link"
                  onClick={() => window.open(base + "/history/" + doc.id + "/pdf", "_blank", "noopener,noreferrer")}
                >
                  Open PDF <ArrowUpRight size={16} />
                </button>
                <button className="link" disabled={pending}
                  onClick={() => run("/history/" + doc.id + "/restore", undefined, "POST")}>
                  {pending ? "Working…" : "Restore PDF"}
                </button>
                <button className="history-remove" title="Permanently delete PDF" aria-label={`Permanently delete ${doc.name}`}
                  disabled={pending} onClick={() => removeHistory(doc)}><X size={18} /></button>
              </article>
            ))}
          </>
        ) : tab === 0 ? (
          <>
            {list.some((d) => d.chunks) && <div className="flex flex-wrap gap-4 my-3" aria-label="Document tools">
              <button className="link" onClick={() => go(3)}><ScanSearch size={17} /> Retrieval Explorer</button>
            </div>}
            <div className="grid grid-cols-2 xl:grid-cols-3 gap-4 my-7">
              {["Documents", "Modules", "Topics"].map((label, i) => {
                const Icon = metrics[i];
                return (
                  <article className={"metric tone" + i} key={label}>
                    <span>
                      <Icon />
                    </span>
                    <div>
                      <small>{label}</small>
                      <strong>
                        {i
                          ? list.reduce((a, d) => a + d[label.toLowerCase()], 0)
                          : list.length}
                      </strong>
                    </div>
                  </article>
                );
              })}
            </div>
            <section
              className="drop"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                upload(e.dataTransfer.files[0]);
              }}
            >
              <div>
                <h2>Turn your reading into study notes</h2>
                <p>
                  Drop a text-based PDF here or{" "}
                  <button
                    className="link"
                    onClick={() => input.current.click()}
                  >
                    browse files
                  </button>
                </p>
                <small>
                  Up to 25 MB · Notes and answers run locally with Ollama
                </small>
              </div>
              <img src="/books.svg" alt="" />
            </section>
            <h2 className="mt-9 mb-4">Your documents</h2>
            {!list.length && (
              <article className="empty">
                <BookOpen />
                Your library is empty. Upload a PDF to begin.
              </article>
            )}
            {list.map((d) => (
              <article key={d.id} className="row">
                <FileText className="text-teal-700 shrink-0" />
                <div className="flex-1 min-w-0">
                  <b>{d.name}</b>
                  <small>
                    {d.pages} pages · {d.modules} modules · {d.chunks} chunks
                  </small>
                  {d.status === "processing" && (
                    <>
                      <small>
                        {d.stage} · {d.progress}%
                      </small>
                      <progress value={d.progress} max="100" />
                    </>
                  )}
                  {d.error && <p role="alert">{d.error}</p>}
                </div>
                <span className={"badge " + d.status}>
                  {d.status === "partial" ? "Indexed" : d.status}
                </span>
                {d.status === "partial" && (
                  <button
                    disabled={pending}
                    onClick={() => run("/" + d.id + "/retry", null, "POST")}
                  >
                    Retry notes
                  </button>
                )}
                {!!d.chunks && (
                  <button
                    className="link"
                    onClick={() => {
                      if (d.modules) openKnowledge(d.id);
                      else { select(d.id); go(3); }
                    }}
                  >
                    Open <ArrowUpRight size={16} />
                  </button>
                )}
                <button
                  aria-label={"Delete " + d.name}
                  disabled={pending || d.status === "processing"}
                  onClick={() =>
                    confirm("Delete " + d.name + " from the library?\nA copy will remain available in History.") &&
                    run("/" + d.id, undefined, "DELETE")
                  }
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))}
          </>
        ) : !current ? (
          <article className="empty">Upload a document first.</article>
        ) : (
          <>
            {tab !== 1 && <select
              aria-label="Document"
              value={current.id}
              onChange={(e) => { select(e.target.value); setModuleId(""); }}
            >
              {list.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>}
            {current.error && <p role="alert">{current.error}</p>}
            {!current.chunks || (tab === 1 && !current.modules) ? (
              <article>
                {current.status === "processing"
                  ? current.stage
                  : "Unavailable. Check the document on the dashboard."}
              </article>
            ) : tab === 4 ? (
              <Evaluation key={current.id} id={current.id} />
            ) : tab === 1 ? (
              moduleId ? format === "text" ? <ModuleLesson key={current.id + ":" + moduleId} id={current.id}
                moduleId={moduleId} api={api} level={level} setLevel={setLevel}
                expanded={expanded} setExpanded={setExpanded} sourceNotes={() => setModuleId("")} /> :
                <MediaLesson key={current.id + ":" + moduleId + ":" + format} id={current.id}
                  moduleId={moduleId} api={api} format={format} level={level} setLevel={setLevel}
                  expanded={!!expanded[level]} setExpanded={() => setExpanded((old) => ({ ...old, [level]: !old[level] }))}
                  sourceNotes={() => setModuleId("")} openModule={(next) => setModuleId(next)} /> :
                <ModuleList key={current.id} id={current.id} name={current.name} format={format}
                  api={api} openModule={(next) => { setModuleId(next); setLevel("easy"); setExpanded({}); }} />
            ) : (
              <Questions
                key={current.id + tab}
                id={current.id}
                chat={tab === 2}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}

function Knowledge({ id }) {
  const [data, set] = useState(),
    [error, fail] = useState("");
  const path = "/" + id + "/knowledge";
  const [progress, setProgress] = useState("");
  const stop = useRef(false);
  useEffect(() => () => { stop.current = true; }, []);
  async function expand(tasks) {
    stop.current = false;
    fail("");
    try {
      for (const [index, [i, j]] of tasks.entries()) {
        if (stop.current) break;
        setProgress("Generating topic " + (index + 1) + " of " + tasks.length);
        const topic = await api(path + "/" + i + "/" + j, null, "POST");
        set(prev => {
          const next = structuredClone(prev);
          next.modules[i].topics[j] = topic;
          return next;
        });
      }
    } catch (e) {
      fail(e.message + " Your source notes are still available.");
    } finally {
      setProgress("");
    }
  }
  useEffect(() => {
    api(path)
      .then(set)
      .catch((e) => fail(e.message));
  }, [id]);
  if (!data) return <p>{error || "Loading notes…"}</p>;
  const remaining = data.modules.flatMap((m,i) =>
    m.topics.flatMap((t,j) => t.generated === false ? [[i,j]] : []));
  return (
    <>
      <div className="flex justify-between gap-4 mb-5">
        <h2>{data.subject}</h2>
        <a href={base + path + "?download=true"}>
          <Download size={16} /> Download JSON
        </a>
      </div>
      {progress ? (
        <article role="status">
          {progress} ? Local generation can take several minutes per topic.
          <button className="link" onClick={() => { stop.current = true; setProgress("Stopping after this topic"); }}>
            Stop after this topic
          </button>
        </article>
      ) : remaining.length > 0 && (
        <article>
          Source notes are ready. Expand individual topics with Qwen, or keep this tab open for all remaining topics.
          <button className="link" onClick={() => expand(remaining)}>
            Expand all ({remaining.length})
          </button>
        </article>
      )}
      {error && <p role="alert">{error}</p>}
      {data.modules.map((m, i) => (
        <details key={i}>
          <summary>
            <ChevronRight />
            {m.title}
          </summary>
          {m.topics.map((t, j) => (
            <div key={j} className="topic">
              {t.generated === false ? (
                <button className="link" disabled={!!progress} onClick={() => expand([[i,j]])}>
                  Expand with Qwen
                </button>
              ) : <h2>{t.title}</h2>}
              <b>{t.definition}</b>
              <p>{t.explanation}</p>
              <div className="flex flex-wrap gap-2">
                {t.key_concepts.map((c, k) => (
                  <span className="badge" key={k}>
                    {c}
                  </span>
                ))}
              </div>
              {t.subtopics.map((s, k) => (
                <p key={k}>
                  <b>{s.title}</b> {s.explanation}
                </p>
              ))}
              {t.examples.map((x, k) => (
                <p key={k}>
                  <b>Example </b>
                  {x}
                </p>
              ))}
              <small>
                Pages {t.pages.join(", ")} · {t.chunk_ids.join(", ")}
              </small>
            </div>
          ))}
        </details>
      ))}
    </>
  );
}

function TutorPassages({ sources, fallback }) {
  const passages = sources.filter((source) =>
    source.text.trim() && source.text.trim() !== source.heading?.trim()
  );
  if (!passages.length) {
    return fallback ? <p>I couldn't extract enough text to answer this question.</p> : null;
  }
  const excerpts = passages.map((source) => (
    <p key={source.id} className="whitespace-pre-wrap">{source.text}</p>
  ));
  return fallback ? excerpts : (
    <details>
      <summary className="cursor-pointer">Supporting text from the PDF</summary>
      {excerpts}
    </details>
  );
}

function Questions({ id, chat }) {
  const [q, set] = useState(""),
    [rows, show] = useState([]),
    [pending, wait] = useState(false),
    [error, fail] = useState("");
  const [phase, status] = useState("");
  const activeRequest = useRef(null);
  useEffect(() => () => activeRequest.current?.abort(), []);
  async function submit(e) {
    e.preventDefault();
    wait(true);
    fail("");
    const question = q;
    const body = {
      question, mode: "hybrid",
      ...(chat ? {
        history: rows.slice(-3).map((r) => ({
          question: r.q, answer: r.answer.slice(0, 1500),
          source_ids: r.sources.slice(0, 10).map((c) => c.id),
        })),
      } : { k: 10 }),
    };
    const index = rows.length;
    function update(changes) {
      show((current) => current.map((row, i) => i === index ? { ...row, ...changes } : row));
    }
    try {
      if (chat) {
        const controller = new AbortController();
        activeRequest.current = controller;
        show([...rows, { q: question, answer: "", sources: [] }]);
        set("");
        status("Finding PDF passages...");
        await streamTutor(id, body, (event) => {
          if (event.type === "sources") {
            update({ sources: event.sources });
            status(event.cached ? "Loading saved answer..." :
              "PDF matches found in " + event.retrieval_seconds.toFixed(2) + "s. Preparing answer...");
          } else if (event.type === "waiting") {
            status(event.message);
          } else if (event.type === "answer") {
            update({ answer: event.answer });
            status("Writing answer...");
          } else if (event.type === "done") {
            update(event);
            status("");
          }
        }, controller.signal);
      } else {
        const data = await api("/" + id + "/search", body);
        show([data.hybrid]);
      }
    } catch (e) {
      if (e.name !== "AbortError") {
        fail(e.message);
        if (chat) update({ answer: "I couldn’t finish the answer.", fallback: true });
      }
    } finally {
      wait(false);
      status("");
      activeRequest.current = null;
    }
  }
  return (
    <>
      <p>
        {chat
          ? "Ask about this PDF. Request detailed explanations, summaries, comparisons, worked examples or quizzes."
          : "Search this PDF for relevant passages. The closest matches appear first."}
      </p>
      <form onSubmit={submit}>
        <input
          maxLength={1000}
          value={q}
          disabled={pending}
          onChange={(e) => set(e.target.value)}
          placeholder={chat ? "Ask about this document…" : "Search passages…"}
        />
        <button className="primary" disabled={pending || !q.trim()}>
          <Send size={16} />
          {pending ? "Working…" : chat ? "Ask" : "Search"}
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {pending && chat && <p role="status">{phase || "Preparing answer..."}</p>}
      {!rows.length && !pending && (
        <article className="empty">
          {chat ? <MessagesSquare /> : <ScanSearch />}
          {chat
            ? "Your conversation will appear here."
            : "Matching passages will appear here."}
        </article>
      )}
      {chat
        ? rows
            .slice()
            .reverse()
            .map((r, i) => (
              <article key={rows.length - i}>
                <b>{r.q}</b>
                <p className="whitespace-pre-wrap">{r.answer}</p>
                {(r.type === "done" || r.fallback) && (
                  <TutorPassages sources={r.sources} fallback={r.fallback} />
                )}
              </article>
            ))
        : rows.length > 0 && (
            <div>
              {!rows[0].length && <p>No matches</p>}
              {rows[0].map((c) => (
                <article key={c.id}>
                  <p className="whitespace-pre-wrap">{c.text}</p>
                </article>
              ))}
            </div>
          )}
    </>
  );
}
createRoot(document.getElementById("root")).render(<PDFPageViewer><App /></PDFPageViewer>);

