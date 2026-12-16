import React, { useEffect, useState } from "react";
import { streamLessonState } from "./lessonStream";
import { ChevronRight, FileText } from "lucide-react";
import WebSupplement from "./WebSupplement";
import { PDFPageLink, pdfPageUrl } from "./PDFPageViewer";

const levels = [
  ["easy", "Easy", "Start with the basics, everyday analogies and simple examples."],
  ["intermediate", "Intermediate", "Study the PDF’s terminology, formulas, methods and worked examples."],
  ["expert", "Expert", "Work through each source section in depth, with analysis wherever the PDF supports it."],
];
const supplementLabels = {
  analogy: "Generated analogy",
  illustrative_example: "Generated illustrative example",
  supplementary_explanation: "Generated supplementary explanation",
  practice_question: "Generated practice question",
};

function LessonText({ value }) {
  // Structured model output can include emphasis. Render it without interpreting HTML.
  return <p className="whitespace-pre-wrap">{value.split(/(\*\*[^*\n]+\*\*)/).map((segment, index) =>
    segment.startsWith("**") && segment.endsWith("**")
      ? <strong key={index}>{segment.slice(2, -2)}</strong>
      : segment
  )}</p>;
}

function SourcePreview({ id, level, preview }) {
  if (level === "expert") {
    return (
      <section aria-label="Expert source sections">
        <strong>Source sections for analysis</strong>
        <ul className="my-2">
          {preview.expert.map(({ heading, page }) => (
            <li key={heading + ":" + page}>
              <PDFPageLink className="link" id={id} page={page} pageTitle={heading}>Page {page} · {heading}</PDFPageLink>
            </li>
          ))}
        </ul>
      </section>
    );
  }
  const excerpt = preview[level];
  return (
    <section aria-label="PDF excerpt">
      <strong>{level === "easy" ? "Start with this passage" : "Technical reading from the PDF"}</strong>
      <p className="whitespace-pre-wrap">{excerpt.text || "Open the original PDF page to see the diagram or example."}</p>
      <PDFPageLink className="link" id={id} page={excerpt.page} pageTitle={excerpt.heading}>Open PDF page {excerpt.page}</PDFPageLink>
    </section>
  );
}

function SourceDiagram({ id, level, sources }) {
  const source = level === "expert" ? sources.at(-1) : sources[0];
  if (!source) return null;
  const url = pdfPageUrl(id, source.page);
  return (
    <figure className="my-3">
      <PDFPageLink id={id} page={source.page} pageTitle={source.heading}>
        <img className="w-full rounded border" src={url} loading="lazy" alt={source.heading + ", PDF page " + source.page} />
      </PDFPageLink>
      <figcaption>Original PDF · Page {source.page}</figcaption>
    </figure>
  );
}

export function KnowledgeTree({ documents, activeDoc, openDocument }) {
  return (
    <ul className="knowledge-tree" aria-label="Knowledge documents">
      {!documents.length && <li>No PDFs uploaded</li>}
      {documents.map((doc) => (
        <li key={doc.id}>
          <button type="button" aria-current={doc.id === activeDoc ? "page" : undefined}
            onClick={() => openDocument(doc.id)}>
            <FileText size={14} /> <span>{doc.name}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

export function ModuleList({ id, name, openModule, api, format = "text" }) {
  const [modules, setModules] = useState(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let ignore = false;
    setError("");
    api("/" + id + "/modules").then((rows) => {
      if (!ignore) setModules(rows);
    }).catch((e) => { if (!ignore) setError(e.message); });
    return () => { ignore = true; };
  }, [id, api, retry]);
  return (
    <section className="module-library" aria-label={"Modules in " + name}>
      <div className="module-library-heading">
        <div>
          <small>YOUR LEARNING MATERIAL</small>
          <h2>{name}</h2>
        </div>
        {modules && <span className="badge">{modules.length} modules</span>}
      </div>
      <p>Choose a module to open its {format === "audio" ? "audio lesson" : format === "slides" ? "slide presentation" : "text lesson"}.</p>
      {error ? <p role="alert">{error} <button onClick={() => setRetry((n) => n + 1)}>Retry loading modules</button></p> :
        !modules ? <p role="status">Loading modules…</p> :
        !modules.length ? <p>No modules available.</p> : (
          <div className="module-grid">
            {modules.map((module, index) => (
              <button className="module-card" type="button" key={module.id}
                onClick={() => openModule(module.id)}>
                <span className="module-index" aria-hidden="true">{String(index + 1).padStart(2, "0")}</span>
                <span className="module-card-copy">
                  <strong>{module.title}</strong>
                  <span>{module.topic_count} {module.topic_count === 1 ? "topic" : "topics"} · Easy / Intermediate / Expert</span>
                </span>
                <ChevronRight className="module-arrow" size={17} aria-hidden="true" />
              </button>
            ))}
          </div>
        )}
    </section>
  );
}

// Keep recently viewed lessons available immediately when returning to a module.
const lessonCache = new Map();
const previewCache = new Map();
function cacheLesson(path, result) {
  lessonCache.delete(path);
  lessonCache.set(path, result);
  if (lessonCache.size > 60) lessonCache.delete(lessonCache.keys().next().value);
}

export default function ModuleLesson({ id, moduleId, api, sourceNotes, level, setLevel, expanded, setExpanded }) {
  const modulePath = "/" + id + "/modules/" + encodeURIComponent(moduleId);
  const [lessons, setLessons] = useState(() => Object.fromEntries(
    levels.map(([key]) => [key, lessonCache.get(modulePath + "/lessons/" + key)])
  ));
  const [preview, setPreview] = useState(() => previewCache.get(modulePath));
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const variant = level + (expanded[level] ? "-expanded" : "");
  const path = modulePath + "/lessons/" + level + (expanded[level] ? "?expanded=true" : "");
  const selected = lessons[variant];
  const content = selected?.parts?.length ? selected : lessons[level];

  useEffect(() => {
    let ignore = false;
    api(modulePath + "/preview").then((result) => {
      previewCache.set(modulePath, result);
      if (previewCache.size > 20) previewCache.delete(previewCache.keys().next().value);
      if (!ignore) setPreview(result);
    }).catch(() => {
      // Lesson requests still report their own errors and can display saved content.
    });
    return () => { ignore = true; };
  }, [modulePath, api]);

  useEffect(() => {
    let ignore = false;
    const controller = new AbortController();
    let timer;
    let reconnects = 0;
    let legacyResumes = 0;
    let latest;
    const legacyLengthFailure = (result) => result?.status === "failed" && /length limit/i.test(result.error || "");
    function receive(result) {
      latest = result;
      const shown = legacyLengthFailure(result) && legacyResumes === 0
        ? { ...result, status: "queued", recovering: true, error: null } : result;
      cacheLesson(path, shown);
      if (!ignore) setLessons((previous) => ({ ...previous, [variant]: shown }));
    }
    async function load() {
      try {
        const result = await api(path, undefined, "POST");
        if (ignore) return;
        receive(result);
        if (["queued", "generating"].includes(result.status)) {
          await streamLessonState(path, receive, controller.signal);
        }
        if (!ignore && legacyLengthFailure(latest) && legacyResumes++ === 0) {
          timer = setTimeout(load, 250);
        }
      } catch (e) {
        if (!ignore && reconnects < 3) {
          setLessons((previous) => previous[variant]
            ? { ...previous, [variant]: { ...previous[variant], status: "queued", recovering: true, error: null } }
            : previous);
          timer = setTimeout(load, 500 * 2 ** reconnects++);
        } else if (!ignore) setError(e.message);
      }
    }
    setError("");
    load();
    return () => { ignore = true; clearTimeout(timer); controller.abort(); };
  }, [path, retry, api]);

  function select(next) {
    if (next === level) return;
    setRetry(0);
    setLevel(next);
  }

  function tabKey(event, index) {
    const next = {
      ArrowLeft: (index + levels.length - 1) % levels.length,
      ArrowRight: (index + 1) % levels.length,
      Home: 0,
      End: levels.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    select(levels[next][0]);
    document.getElementById("lesson-tab-" + levels[next][0])?.focus();
  }

  const title = selected?.title || preview?.title || "Module";
  return (
    <section className="learning-panel">
      <div className="flex flex-wrap justify-between items-center gap-3 mb-3">
        <h2>{title}</h2>
        <div className="flex gap-3">
          {(selected?.status === "ready" || expanded[level]) && <button className="link"
            onClick={() => setExpanded((previous) => ({ ...previous, [level]: !previous[level] }))}>
            {expanded[level] ? "Main explanation" : "More detail"}
          </button>}
          <button className="link" onClick={sourceNotes}>All modules</button>
        </div>
      </div>
      <div className="learning-tabs" role="tablist" aria-label="Learning level">
        {levels.map(([key, name], index) => (
          <button key={key} id={"lesson-tab-" + key} role="tab" type="button"
            tabIndex={key === level ? 0 : -1}
            aria-controls="lesson-panel" aria-selected={key === level}
            onKeyDown={(event) => tabKey(event, index)} onClick={() => select(key)}>{name}</button>
        ))}
      </div>
      <div role="tabpanel" id="lesson-panel" aria-labelledby={"lesson-tab-" + level}>
        <p>{levels.find(([key]) => key === level)[2]}</p>
        {error ? <p role="alert">{error} <button onClick={() => setRetry((n) => n + 1)}>Retry</button></p> :
          !selected ? <p role="status">Checking for a saved lesson…</p> :
          selected.status === "idle" ? <p role="status">Starting your lesson…</p> :
          selected.status === "failed" ? (
            <p role="alert">{selected.error} <button onClick={() => setRetry((n) => n + 1)}>Resume lesson</button></p>
          ) : selected.status === "queued" ? (
            <p role="status">{selected.recovering ? "Completing the explanation automatically…" : selected.parts.length > 0
              ? `Completed ${selected.parts.length} of ${selected.total} sections. Waiting for the next section…`
              : "Waiting for local Qwen. PDF excerpts are available below."}</p>
          ) :
            selected.status === "generating" ? (
              <p role="status">{selected.recovering ? "Completing the explanation automatically…" : `Completed ${selected.parts.length} of ${selected.total} sections. You can switch levels while Qwen works.`}</p>
            ) : null}
        {(selected?.topics || content?.topics || preview?.topics || []).map((topic, index) => {
          const generatedParts = selected?.parts.filter((part) => part.topic_index === index) || [];
          const parts = generatedParts.length ? generatedParts
            : expanded[level] ? lessons[level]?.parts.filter((part) => part.topic_index === index) || [] : [];
          const excerpt = preview?.previews[index];
          return (
            <article key={index}>
              <h3>{topic}</h3>
              {selected?.draft?.topic_index === index && selected.status === "generating" && (
                <div className="lesson-section" aria-live="polite">
                  <small>Generating · Draft pending source validation</small>
                  <LessonText value={selected.draft.explanation || ""} />
                  <LessonText value={selected.draft.key_idea || selected.draft.worked_detail || selected.draft.technical_analysis || ""} />
                </div>
              )}
              {!parts.length && (excerpt ? <SourcePreview id={id} level={level} preview={excerpt} /> :
                <p>{selected?.status === "ready" ? "No explanation was generated for this topic." : "Preparing this section…"}</p>)}
              {parts.map((part, partIndex) => (
                <section className="lesson-section" key={partIndex}>
                  {part.heading !== topic && <h4>{part.heading}</h4>}
                  {part.source_headings?.length > 1 && <p>{part.source_headings.join(" · ")}</p>}
                  {part.focus_text && (
                    <div className={level === "easy" ? "lesson-supplement" : ""}>
                      <strong>{part.focus_label}</strong>
                      <LessonText value={part.focus_text} />
                    </div>
                  )}
                  <LessonText value={part.explanation} />
                  {part.source_activity && <SourceDiagram id={id} level={level} sources={part.sources} />}
                  {part.supplements.map((item, i) => (
                    <div className="lesson-supplement" key={i}>
                      <strong>{supplementLabels[item.kind]}</strong>
                      <LessonText value={item.text} />
                    </div>
                  ))}
                  <details>
                    <summary>PDF sources · Pages {[...new Set(part.sources.map((source) => source.page))].join(", ")}</summary>
                    {part.sources.map((source) => (
                      <div key={source.id}>
                        <PDFPageLink className="link" id={id} page={source.page} pageTitle={source.heading}>
                          Page {source.page} · {source.heading}
                        </PDFPageLink>
                        <p className="whitespace-pre-wrap">{source.text}</p>
                      </div>
                    ))}
                    {part.processed_pages?.filter((page) => !part.sources.some((source) => source.page === page))
                      .map((page) => (
                        <PDFPageLink className="link" key={page} id={id} page={page}>
                          Other page in this section · {page}
                        </PDFPageLink>
                      ))}
                  </details>
                </section>
              ))}
            </article>
          );
        })}
        <WebSupplement key={modulePath + level} modulePath={modulePath} level={level} api={api} />
      </div>
    </section>
  );
}
