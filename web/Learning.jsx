import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, FileText } from "lucide-react";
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

export function KnowledgeTree({ documents, activeDoc, activeModule, openDocument, openModule, api }) {
  const [expanded, setExpanded] = useState({});
  const [modules, setModules] = useState({});
  const [errors, setErrors] = useState({});
  const [loading, setLoading] = useState({});

  async function load(doc) {
    setLoading((old) => ({ ...old, [doc.id]: true }));
    setErrors((old) => ({ ...old, [doc.id]: "" }));
    try {
      const rows = await api("/" + doc.id + "/modules");
      setModules((old) => ({ ...old, [doc.id]: rows }));
    } catch (e) {
      setErrors((old) => ({ ...old, [doc.id]: e.message }));
    } finally {
      setLoading((old) => ({ ...old, [doc.id]: false }));
    }
  }

  function toggle(doc) {
    const open = !expanded[doc.id];
    setExpanded((old) => ({ ...old, [doc.id]: open }));
    if (open) {
      openDocument(doc.id);
    }
  }

  useEffect(() => {
    for (const doc of documents) {
      if (expanded[doc.id] && doc.modules && modules[doc.id] === undefined &&
          !errors[doc.id] && !loading[doc.id]) load(doc);
    }
  }, [documents, expanded, modules, errors, loading]);

  return (
    <ul className="knowledge-tree" aria-label="Knowledge documents">
      {!documents.length && <li>No PDFs uploaded</li>}
      {documents.map((doc) => {
        const open = Boolean(expanded[doc.id]);
        return (
          <li key={doc.id}>
            <button type="button" aria-expanded={open} onClick={() => toggle(doc)}>
              {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <FileText size={14} /> <span>{doc.name}</span>
            </button>
            {open && <ul aria-label={"Modules in " + doc.name}>
              {loading[doc.id] && <li role="status">Loading modules…</li>}
              {errors[doc.id] && <li><button onClick={() => load(doc)}>Retry loading modules</button></li>}
              {!loading[doc.id] && !errors[doc.id] && !modules[doc.id]?.length && (
                <li>{doc.status === "processing" ? "Preparing modules…" : "No modules available"}</li>
              )}
              {modules[doc.id]?.map((module) => (
                <li key={module.id}>
                  <button type="button"
                    aria-current={doc.id === activeDoc && module.id === activeModule ? "page" : undefined}
                    onClick={() => openModule(doc.id, module.id)}>
                    <span>{module.title}</span>
                  </button>
                </li>
              ))}
            </ul>}
          </li>
        );
      })}
    </ul>
  );
}

export default function ModuleLesson({ id, moduleId, api, sourceNotes }) {
  const [level, setLevel] = useState("easy");
  const [lessons, setLessons] = useState({});
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const modulePath = "/" + id + "/modules/" + encodeURIComponent(moduleId);
  const path = modulePath + "/lessons/" + level;
  const selected = lessons[level];

  useEffect(() => {
    let ignore = false;
    api(modulePath + "/preview").then((result) => {
      if (!ignore) setPreview(result);
    }).catch(() => {
      // Lesson requests still report their own errors and can display saved content.
    });
    return () => { ignore = true; };
  }, [modulePath, api]);

  useEffect(() => {
    let ignore = false;
    let timer;
    async function load(start) {
      try {
        const result = await api(path, undefined, start ? "POST" : "GET");
        if (ignore) return;
        setLessons((previous) => ({ ...previous, [level]: result }));
        if (!start && result.status === "idle") {
          // A quick tab switch can cancel the timer before it queues an unused lesson.
          timer = setTimeout(() => load(true), 200);
        } else if (["queued", "generating"].includes(result.status)) {
          timer = setTimeout(() => load(false), 1000);
        }
      } catch (e) {
        if (!ignore) setError(e.message);
      }
    }
    setError("");
    load(retry > 0);
    return () => { ignore = true; clearTimeout(timer); };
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
        <button className="link" onClick={sourceNotes}>All source notes</button>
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
            <p role="status">{selected.parts.length > 0
              ? `Completed ${selected.parts.length} of ${selected.total} sections. Waiting for the next section…`
              : "Waiting for local Qwen. PDF excerpts are available below."}</p>
          ) :
            selected.status === "generating" ? (
              <p role="status">Completed {selected.parts.length} of {selected.total} sections. You can switch levels while Qwen works.</p>
            ) : null}
        {(selected?.topics || preview?.topics || []).map((topic, index) => {
          const parts = selected?.parts.filter((part) => part.topic_index === index) || [];
          const excerpt = preview?.previews[index];
          return (
            <article key={index}>
              <h3>{topic}</h3>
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
      </div>
    </section>
  );
}
