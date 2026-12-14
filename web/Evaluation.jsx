import React, { useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";

const percent = (value) => typeof value === "number" ? (value * 100).toFixed(1) + "%" : "Not measured";
const number = (value, unit = "") => typeof value === "number" ? value.toFixed(2) + unit : "Not measured";

export default function Evaluation({ id }) {
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [split, setSplit] = useState("test");
  const [k, setK] = useState(null);
  async function refresh() {
    try {
      const response = await fetch("/api/documents/" + id + "/evaluation");
      if (!response.ok) throw Error("Could not load evaluation reports.");
      setReport(await response.json());
      setError("");
    } catch (e) { setError(e.message); }
  }
  useEffect(() => {
    setReport(null); setK(null);
    refresh();
    const timer = setInterval(refresh, 15000);
    return () => clearInterval(timer);
  }, [id]);
  if (error) return <p role="alert">{error}</p>;
  if (!report) return <p>Loading evaluation...</p>;
  if (!report.available) return <article>No evaluation has been recorded for this PDF. Reports are document-specific.</article>;
  const selectedK = k ?? report.selection?.k ?? 3;
  const rows = Object.entries(report.stages).flatMap(([stage, result]) =>
    result.summary.filter((r) => r.split === split && r.k === selectedK).map((r) => ({ ...r, stage })));
  const cases = report.questions.filter((q) => q.split === split);
  return (
    <section className="evaluation">
      <p>Measured results from this PDF. Missing values indicate checks that have not been completed.</p>
      <div className="flex flex-wrap gap-3 items-center my-4">
        <label>Question split
          <select aria-label="Evaluation split" value={split} onChange={(e) => setSplit(e.target.value)}>
            <option value="test">Held-out test</option><option value="tuning">Tuning</option>
          </select>
        </label>
        <label>Top-K
          <select aria-label="Evaluation Top K" value={selectedK} onChange={(e) => setK(Number(e.target.value))}>
            {[1, 2, 3, 4, 5, 8, 10].map((value) => <option key={value}>{value}</option>)}
          </select>
        </label>
        <button onClick={refresh}><RefreshCw size={16} />Refresh</button>
        {["json", "csv"].map((format) => <a key={format} className="underline flex gap-2" download
          href={"/api/documents/" + id + "/evaluation/export?format=" + format}><Download size={16} />{format.toUpperCase()}</a>)}
      </div>
      <article>
        <h2>Retrieval accuracy</h2>
        <p>{cases.length} manually labelled questions in this split. Values are macro averages across questions.</p>
        <div className="overflow-x-auto">
          <table>
            <thead><tr>{["Stage", "Method", "P@K", "R@K", "Hit rate", "MRR@K", "NDCG@K"].map((h) => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>{rows.map((r) => <tr key={r.stage + r.mode}>
              <td>{r.stage}</td><td>{r.mode}</td>
              {[r.precision, r.recall, r.hit_rate, r.mrr, r.ndcg].map((v, i) => <td key={i}>{percent(v)}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
        {rows.filter((r) => r.mode === "hybrid" || r.mode === "selected").map((r) => (
          <div key={r.stage + r.mode} className="my-3">
            <label>{r.stage} {r.mode} NDCG <progress className="w-full" max="1" value={r.ndcg} /></label>
          </div>
        ))}
        <p>Precision divides by K, including empty slots. Recall counts anchor-matching chunks, so overlap can change its denominator.</p>
      </article>
      <article>
        <h2>Processing, latency and modules</h2>
        <div className="overflow-x-auto"><table>
          <thead><tr><th>Stage</th><th>Chunks</th><th>Processing</th><th>Peak Python RSS</th><th>Modules / limit</th><th>Topic coverage</th><th>Warm retrieval p50</th></tr></thead>
          <tbody>{Object.entries(report.stages).map(([stage, r]) => <tr key={stage}>
            <td>{stage}</td><td>{r.build.chunks}</td><td>{number(r.build.processing_seconds, " s")}</td>
            <td>{number(r.build.memory.peak_rss_mb, " MB")}</td><td>{r.modules.module_count} / {r.modules.module_limit}</td>
            <td>{percent(r.modules.topic_chunk_coverage)}</td>
            <td>{number(rows.find((x) => x.stage === stage)?.warm_query_p50_ms, " ms")}</td>
          </tr>)}</tbody>
        </table></div>
        <p>Retrieval timing combines semantic search, BM25 and fusion. Memory measures the evaluation Python process and excludes Ollama.</p>
        {report.selection && <p>Settings were selected on tuning questions only. Selected Top-K is {report.selection.k}.</p>}
        {Object.entries(report.stages).map(([stage, r]) => <details key={stage}>
          <summary>{stage} module checks</summary>
          <p>Exact duplicate chunks {percent(r.modules.exact_duplicate_chunk_rate)} · Heading similarity proxy {number(r.modules.heading_centroid_similarity_mean)}</p>
          <p>All topic assignments cover {percent(r.modules.topic_chunk_coverage)} of indexed chunks.</p>
          {(r.modules.source_review?.flags || []).map((f, i) => <p key={i}>{f.module} · {f.issue}</p>)}
          <p>{r.source_audit?.note}</p>
        </details>)}
        {report.performance && <details>
          <summary>Separate retrieval-method latency measurements</summary>
          <div className="overflow-x-auto"><table>
            <thead><tr><th>Stage</th><th>Method</th><th>Cold-query p50</th><th>Warm p50</th><th>Warm p95</th></tr></thead>
            <tbody>{Object.entries(report.performance.stages).flatMap(([stage, value]) =>
              Object.entries(value.retrieval).map(([mode, r]) => <tr key={stage + mode}>
                <td>{stage}</td><td>{mode}</td><td>{number(r.cold.p50_ms, " ms")}</td>
                <td>{number(r.warm.p50_ms, " ms")}</td><td>{number(r.warm.p95_ms, " ms")}</td>
              </tr>))}</tbody>
          </table></div>
          <p>{report.performance.protocol}</p>
        </details>}
      </article>
      <article>
        <h2>Answer quality and response time</h2>
        <p>RAGAS uses the local Qwen model as judge. Source reviews were performed by Codex. Independent human review is still needed. These are sampled answers, not the full retrieval test set.</p>
        {Object.entries(report.answers).flatMap(([stage, data]) => (data?.rows || [])
          .filter((r) => r.split === split).map((r) => <details key={stage + r.case_id}>
            <summary>{stage} · {r.case_id} · {r.question}</summary>
            <p className="whitespace-pre-wrap">{r.answer || r.error}</p>
            <p>The reference answer is {r.reference}</p>
            <p>First text {number(r.first_text_seconds, " s")} · Complete {number(r.response_seconds, " s")}</p>
            <p>RAGAS faithfulness {percent(r.ragas?.faithfulness?.value)} · Answer relevance {percent(r.ragas?.answer_relevance?.value)} · Context relevance {percent(r.ragas?.context_relevance?.value)}</p>
            <p>Manual faithfulness {percent(r.manual_review?.faithfulness)} · Citation accuracy {percent(r.manual_review?.citation_accuracy)}</p>
            <p>Context relevance from source review {percent(r.manual_review?.context_relevance)}</p>
            {r.ragas?.faithfulness?.error && <p role="status">Faithfulness judge failed. {r.ragas.faithfulness.error}</p>}
            <p>{r.manual_review?.notes || "Manual review pending."}</p>
          </details>))}
      </article>
      <article>
        <h2>Verifiable questions</h2>
        {cases.map((q) => <details key={q.id}><summary>{q.id} · {q.question}</summary>
          <p>{q.ground_truth}</p>
          {q.evidence.map((e, i) => <p key={i}>PDF page {e.page} · “{e.quote}”</p>)}
        </details>)}
      </article>
    </section>
  );
}
