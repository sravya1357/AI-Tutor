import React, { useEffect, useRef, useState } from "react";
import { streamLessonState } from "./lessonStream";

function hasEvidence(result) {
  const expectedKinds = ["topic_explanation", "everyday_example", "real_world_example"];
  return Array.isArray(result.sections) && result.sections.length === expectedKinds.length &&
    result.sections.every((section, index) => section?.kind === expectedKinds[index]) &&
    Array.isArray(result.sources) && result.sources.length > 0 && result.sections.every((section) =>
      section && typeof section.text === "string" && section.text.trim() && Array.isArray(section.citations) &&
      section.citations.length > 0 && section.citations.every((citation) => {
        if (!citation || typeof citation.quote !== "string") return false;
        const source = result.sources.find((item) => item?.id === citation.source_id);
        const normalize = (value) => typeof value === "string" ? value.replace(/\s+/g, " ").trim().toLowerCase() : "";
        return source && /^https?:\/\//i.test(source.url) && citation.quote?.trim().length >= 12 &&
          normalize(source.text).includes(normalize(citation.quote));
      }));
}

const progressText = {
  queued: "Waiting for model availability",
  searching: "Searching educational sources…",
  preparing: "Preparing Tavily evidence…",
  ranking: "Selecting relevant evidence…",
  waiting: "Waiting for model availability",
  cancelling: "Cancelling web request…",
  generating: "Writing a supplement from the PDF context and web evidence…",
};
const sectionLabels = {
  topic_explanation: "Topic explanation",
  everyday_example: "Everyday example",
  real_world_example: "Real-world example",
};

export default function WebSupplement({ modulePath, level, api }) {
  const [result, setResult] = useState({ status: "idle" });
  const [attempt, setAttempt] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const [previous, setPrevious] = useState(null);
  const requested = useRef(false);
  const regenerate = useRef(false);
  const [retryReady, setRetryReady] = useState(true);
  const path = modulePath + "/web/" + level + (expanded ? "?expanded=true" : "");

  useEffect(() => {
    let ignore = false;
    const controller = new AbortController();
    function receive(response) {
      if (ignore) return;
      if (["ready", "partial"].includes(response.status) && !hasEvidence(response)) {
        setResult({ status: "error", message: "No validated supporting evidence was returned. Please retry. Your PDF lesson is available above." });
        return;
      }
      setResult(response);
    }
    async function load(start) {
      try {
        const response = await api(path + (start && regenerate.current ? (expanded ? "&" : "?") + "regenerate=true" : ""), undefined, start ? "POST" : "GET");
        if (ignore) return;
        receive(response);
        if (progressText[response.status]) await streamLessonState(path, receive, controller.signal);
      } catch (error) {
        if (!ignore) setResult({ status: "error", message: error.message === "Not Found"
          ? "Web learning is unavailable on this server. The backend needs the latest update."
          : error.message });
      }
    }
    load(attempt > 0);
    return () => { ignore = true; controller.abort(); };
  }, [path, attempt, api]);

  useEffect(() => {
    if (!["error", "busy"].includes(result.status) || !result.retry_after_seconds) {
      setRetryReady(true);
      return;
    }
    setRetryReady(false);
    const timer = setTimeout(() => setRetryReady(true), result.retry_after_seconds * 1000);
    return () => clearTimeout(timer);
  }, [result]);

  const loading = Boolean(progressText[result.status]);
  const failed = ["error", "busy", "cancelled"].includes(result.status);
  const ready = ["ready", "partial"].includes(result.status);
  useEffect(() => {
    if (!loading) requested.current = false;
  }, [loading]);
  function request() {
    if (requested.current || loading || !retryReady) return;
    requested.current = true;
    regenerate.current = ready;
    setResult({ status: "queued" });
    setAttempt((previous) => previous + 1);
  }
  function moreDetail() {
    if (requested.current || loading) return;
    requested.current = true;
    regenerate.current = false;
    setPrevious(result);
    setResult({ status: "queued" });
    setExpanded(true);
    setAttempt((count) => count + 1);
  }
  function concise() {
    regenerate.current = false;
    setExpanded(false);
    setResult(previous);
    setPrevious(null);
  }
  return (
    <section className="web-supplement" aria-label="More information from the web" aria-busy={loading}>
      <div className="flex flex-wrap justify-between items-center gap-3">
        <h3>More information from the web</h3>
        <div className="flex gap-3">
        {expanded && previous && <button type="button" className="link" onClick={concise}>Concise explanation</button>}
        {ready && !expanded && <button type="button" className="link" onClick={moreDetail}>More detail</button>}
        <button type="button" className="primary" disabled={loading || !retryReady} onClick={request}>
          {loading ? "Loading…" : failed ? "Retry" : ready ? "Regenerate" : "More Information"}
        </button>
        </div>
      </div>
      {result.status === "idle" && <p>Get a clear topic explanation, an everyday example, and a practical real-world application.</p>}
      {loading && <p role="status">{progressText[result.status]} Your PDF lesson is available above.</p>}
      {loading && result.draft && <div aria-live="polite">
        <small>Generating · Draft pending evidence validation</small>
        {Object.entries(sectionLabels).map(([kind, label]) => result.draft[kind] && (
          <div key={kind}><h4>{label}</h4><p>{result.draft[kind]}</p></div>
        ))}
      </div>}
      {failed && <p role="alert">{result.message} {!retryReady && "Please wait a few seconds before retrying."}</p>}
      {!ready && previous && <div>
        <small>Your concise explanation</small>
        {previous.sections.map((section) => <div key={section.kind}><h4>{sectionLabels[section.kind]}</h4><p>{section.text}</p>
          {section.citations.map((citation) => {
            const source = previous.sources.find((item) => item.id === citation.source_id);
            return source && <a key={source.id} className="link" href={source.url} target="_blank" rel="noopener noreferrer">{source.title}</a>;
          })}
        </div>)}
      </div>}
      {ready && <>
        {result.status === "partial" && <p role="status">Some sources were unavailable. This supplement uses the evidence listed below.</p>}
        {result.warnings?.map((warning) => <p key={warning}>{warning}</p>)}
        {result.sections.map((section, index) => (
          <div key={index} className="my-3">
            <h4>{sectionLabels[section.kind]}</h4>
            <p className="whitespace-pre-wrap">{section.text}</p>
            <div className="flex flex-wrap gap-3" aria-label="Sources for this explanation">
              {section.citations.map((citation) => {
                const source = result.sources.find((item) => item?.id === citation.source_id);
                if (!source || !/^https?:\/\//i.test(source.url)) return null;
                return <a key={source.id} href={source.url} target="_blank" rel="noopener noreferrer" className="link">
                  {source.title}
                </a>;
              })}
            </div>
            <details open>
              <summary>Supporting evidence</summary>
              {section.citations.map((citation) => (
                <blockquote key={citation.source_id} className="my-2">{citation.quote}</blockquote>
              ))}
            </details>
          </div>
        ))}
        <small>{result.cached ? "Saved supplement · Original timings" : "Tavily supplement"} · {result.elapsed_seconds}s total</small>
        <p><small>{result.evidence_cached ? "Reused web evidence. No new Tavily search." : "New Tavily evidence."} Regenerate reuses valid evidence while refreshing the explanation.</small></p>
        {result.timings && <dl className="flex flex-wrap gap-4 my-2" aria-label="Web supplement latency">
          {[["search_seconds", "Search"], ["preparation_seconds", "Evidence preparation"], ["ranking_seconds", "Ranking"],
            ["model_wait_seconds", "Model wait"], ["first_text_seconds", "First text"], ["generation_seconds", "Generation"]].map(([key, label]) => (
              <div key={key}><dt>{label}</dt><dd>{Number(result.timings[key] || 0).toFixed(2)}s</dd></div>
            ))}
        </dl>}
      </>}
    </section>
  );
}
