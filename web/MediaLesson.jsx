import React, { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";

const levels = ["easy", "intermediate", "expert"];
const memory = new Map();

export default function MediaLesson({ id, moduleId, api, format, level, setLevel, expanded, setExpanded, sourceNotes, openModule }) {
  const [language, setLanguage] = useState("en");
  const path = `/${id}/modules/${encodeURIComponent(moduleId)}/media/${format}/${level}?expanded=${expanded}&language=${language}`;
  const [snapshot, setSnapshot] = useState(() => ({ path, data: memory.get(path) }));
  const state = snapshot.path === path ? snapshot.data : memory.get(path);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [modules, setModules] = useState([]);
  useEffect(() => {
    let cancelled = false;
    api(`/${id}/modules`).then((rows) => { if (!cancelled) setModules(rows); }).catch(() => {});
    return () => { cancelled = true; };
  }, [id, api]);
  useEffect(() => {
    let cancelled = false, timer;
    const controller = new AbortController();
    const owner = crypto.randomUUID();
    setSnapshot({ path, data: memory.get(path) }); setError("");
    function receive(data) {
      if (cancelled) return;
      memory.set(path, data);
      if (memory.size > 30) memory.delete(memory.keys().next().value);
      setSnapshot({ path, data });
    }
    async function poll(prepare = false) {
      try {
        const data = await api(prepare ? path + "&owner=" + owner : path, undefined, prepare ? "POST" : "GET", controller.signal);
        if (cancelled) return;
        receive(data);
        if (["idle", "paused"].includes(data.status) || (data.status === "waiting_lesson" && data.lesson_status === "ready")) {
          timer = setTimeout(() => poll(true), 100);
        } else if (!["ready", "failed"].includes(data.status) && !(["waiting_lesson", "waiting_sections"].includes(data.status) && data.lesson_status === "failed")) {
          // Show the first playable sentence promptly instead of adding up
          // to a second after the backend has already synthesized it.
          const delay = format === "audio" && data.status !== "waiting_lesson" ? 200 : 500;
          timer = setTimeout(() => poll(false), delay);
        }
      } catch (e) { if (!cancelled) setError(e.message); }
    }
    poll(true);
    return () => {
      cancelled = true; clearTimeout(timer); controller.abort();
      const [endpoint, query] = path.split("?");
      fetch(`/api/documents${endpoint}/pause?${query}&owner=${owner}`, { method: "POST", keepalive: true }).catch(() => {});
    };
  }, [path, retry, api]);
  const download = (name) => `/api/documents/${id}/media/${state.id}/${name}` +
    (format === "slides" && ["lesson.pptx", "materials.zip"].includes(name) ? "?layout=5" : "");
  const index = modules.findIndex((m) => m.id === moduleId);
  return <section className="learning-panel media-panel">
    <div className="media-heading"><div><small>{format === "audio" ? "LISTEN TO YOUR LESSON" : "PRESENTATION"}</small>
      <h2>{state?.title || modules[index]?.title || "Module"}</h2></div>
      <div className="media-toolbar"><button className="link" onClick={setExpanded}>{expanded ? "Main explanation" : "More detail"}</button>
        <button className="link" onClick={sourceNotes}>All modules</button></div></div>
    <div className="learning-tabs" role="tablist" aria-label="Learning level">{levels.map((key) =>
      <button role="tab" aria-selected={level === key} key={key} onClick={() => setLevel(key)}>{key[0].toUpperCase() + key.slice(1)}</button>)}</div>
    {format === "audio" && <label className="media-language">Audio language <select aria-label="Audio language" value={language} onChange={(e) => setLanguage(e.target.value)}>
      <option value="en">English</option><option value="te">తెలుగు · Telugu</option><option value="hi">हिन्दी · Hindi</option></select></label>}
    {(error || state?.error || state?.lesson_error) && <p role="alert">{error || state.error || state.lesson_error} <button onClick={() => setRetry((n) => n + 1)}>Retry preparation</button></p>}
    {!state ? <p role="status">Checking saved content…</p> : state.status !== "ready" && state.status !== "failed" ?
      <div role="status" className="media-progress"><p>{state.status === "waiting_lesson" ?
        `${format === "audio" ? "Preparing the first text section" : "Preparing the selected PDF lesson"}${state.total_sections ? ` · ${state.completed_sections} of ${state.total_sections} sections complete` : ""}…` :
        state.status === "waiting_sections" ? "Listening can continue while the next text section is generated…" :
        state.status === "paused" ? "Resuming saved preparation…" : state.status === "queued" && !state.completed_sentences ? "Waiting for model availability…" :
        state.stage === "script" ? "Preparing your teaching narration…" :
        format === "audio" ? "Preparing audio · You can listen as soon as the first sentence is ready." : "Preparing your slides…"}</p>
        <progress max="100" value={state.progress || 0} />{state.total_sentences > 0 ?
          <small>{state.completed_sentences} of {state.total_sentences} available sentences ready{state.source_complete === false ? ` · ${state.completed_sections} of ${state.total_sections || "…"} text sections complete` : ""} · The full download is available when finished.</small> :
          state.progress > 0 && <small>{state.progress}% prepared</small>}</div> : null}
    {format === "audio" && state?.sentences?.length > 0 && <AudioLesson key={path + state.id} state={state} download={download} />}
    {format === "slides" && state?.deck && <Presentation key={path + state.id} deck={state.deck} id={id} />}
    {state?.status === "ready" && <div className="media-downloads">
      <a className="link" href={download(format === "audio" ? "lesson.wav" : "lesson.pptx")} download>{format === "audio" ? "Download WAV" : "Download PowerPoint"}</a>
      {format === "audio" && <a className="link" href={download("transcript.txt")} download>Download spoken transcript</a>}
      <a className="link" href={download("materials.zip")} download>Download module materials</a></div>}
    <div className="media-toolbar module-navigation"><button disabled={index <= 0} onClick={() => openModule(modules[index - 1].id)}>Previous module</button>
      <button disabled={index < 0 || index >= modules.length - 1} onClick={() => openModule(modules[index + 1].id)}>Next module</button></div>
  </section>;
}

function AudioLesson({ state, download }) {
  // Two small native players: the next sentence loads while the current one
  // speaks. Swapping players preserves that decoded buffer and native controls.
  const players = useRef([]), active = useRef(0), cursor = useRef(0);
  const wantsPlayback = useRef(true), mounted = useRef(true);
  const transition = useRef(false), pendingSeek = useRef(0);
  const volume = useRef({ volume: 1, muted: false });
  const attempts = useRef([0, 0]);
  const readingBuffer = useRef(true);
  const [buffering, setBuffering] = useState(true);
  const [slot, setSlot] = useState(0), [listening, setListening] = useState(true);
  const [blocked, setBlocked] = useState(false), [playError, setPlayError] = useState("");
  const [index, setIndex] = useState(0), [speed, setSpeed] = useState(1), [position, setPosition] = useState(0);
  const sentence = state.sentences[index];
  const ready = state.sentences.filter((s) => s.duration).length;
  const clip = sentence?.duration ? download(`${sentence.id}.wav`) : undefined;
  const next = state.sentences[index + 1];
  const upcoming = next?.duration ? download(`${next.id}.wav`) : undefined;
  const urls = slot === 0 ? [clip, upcoming] : [upcoming, clip];

  function intend(value) {
    wantsPlayback.current = value;
    setListening(value);
  }
  function start(player, currentSlot, force = false) {
    if (!mounted.current || currentSlot !== active.current || !player?.src) return;
    const selectedIndex = cursor.current;
    player.playbackRate = speed;
    player.volume = volume.current.volume;
    player.muted = volume.current.muted;
    if (player.readyState >= 1) {
      if (pendingSeek.current) player.currentTime = pendingSeek.current;
      pendingSeek.current = 0;
      transition.current = false;
    }
    if (!wantsPlayback.current) return;
    if (force) readingBuffer.current = false;
    // Keep a sentence in reserve before starting or recovering from an
    // underrun. Do not hold a short completed section waiting for all text.
    const canContinue = upcoming || ["ready", "waiting_sections"].includes(state.status) || state.lesson_status === "failed";
    if (readingBuffer.current && !canContinue) { setBuffering(true); return; }
    readingBuffer.current = false; setBuffering(false);
    attempts.current[currentSlot] += 1;
    player.play().then(() => {
      if (!mounted.current || active.current !== currentSlot || cursor.current !== selectedIndex) return;
      // A pause can arrive while play() is awaiting downloaded audio.
      if (!wantsPlayback.current) { player.pause(); return; }
      setBlocked(false); setPlayError("");
    }).catch((error) => {
      if (!mounted.current || active.current !== currentSlot || cursor.current !== selectedIndex || !wantsPlayback.current) return;
      if (error.name === "NotAllowedError") {
        intend(false); setBlocked(true);
      } else if (error.name !== "AbortError") {
        intend(false); setPlayError("Could not play this sentence. Press Start reading to try again.");
      }
    }).finally(() => { attempts.current[currentSlot] = Math.max(0, attempts.current[currentSlot] - 1); });
  }
  useEffect(() => {
    players.current.forEach((player) => { if (player) player.playbackRate = speed; });
  }, [speed]);
  useEffect(() => {
    if (clip) start(players.current[slot], slot);
  }, [clip, upcoming, slot, state.status]);
  useEffect(() => {
    if (state.source_complete && index >= state.sentences.length) {
      intend(false);
      const last = state.sentences.length - 1;
      select(last, state.sentences[last].duration || 0);
    }
  }, [state.source_complete, state.sentences.length, index]);
  useEffect(() => {
    mounted.current = true;
    const elements = players.current;
    return () => {
      mounted.current = false; wantsPlayback.current = false;
      elements.forEach((player) => {
        if (player) { player.pause(); player.removeAttribute("src"); player.load(); }
      });
      players.current = [];
    };
  }, []);
  function select(nextIndex, offset = 0, force = false) {
    setPosition((state.sentences[nextIndex]?.start ?? state.duration ?? 0) + offset);
    pendingSeek.current = offset;
    if (force) readingBuffer.current = false;
    else if (!state.sentences[nextIndex]?.duration) readingBuffer.current = true;
    setBuffering(readingBuffer.current);
    if (nextIndex === cursor.current) {
      if (players.current[active.current]?.readyState >= 1) {
        players.current[active.current].currentTime = offset; pendingSeek.current = 0;
      }
      start(players.current[active.current], active.current);
      return;
    }
    transition.current = true;
    const previous = active.current;
    active.current = 1 - previous;
    cursor.current = nextIndex;
    // Ignore the old player's delayed pause/ended events after this point.
    players.current[previous]?.pause();
    setIndex(nextIndex); setSlot(active.current);
  }
  return <div className="audio-lesson" data-artifact-id={state.id} data-source-complete={state.source_complete !== false}
    data-playback-state={listening ? clip && !buffering ? "playing" : "buffering" : "paused"}>
    {[0, 1].map((currentSlot) => <audio key={currentSlot} ref={(element) => { if (element) players.current[currentSlot] = element; }}
      src={urls[currentSlot]} controls={currentSlot === slot} hidden={currentSlot !== slot} preload="auto"
      aria-label={currentSlot === slot ? "Lesson audio" : "Next sentence buffer"}
      onLoadedMetadata={(event) => {
        const player = event.currentTarget;
        player.playbackRate = speed; player.volume = volume.current.volume; player.muted = volume.current.muted;
        if (currentSlot === active.current) start(player, currentSlot);
      }}
      onPlay={(event) => {
        if (event.currentTarget.paused) return;
        if (currentSlot !== active.current || !mounted.current) { event.currentTarget.pause(); return; }
        if (!wantsPlayback.current && attempts.current[currentSlot]) { event.currentTarget.pause(); return; }
        // A native Play click also resumes a previously paused playlist.
        readingBuffer.current = false; setBuffering(false);
        intend(true); setBlocked(false); setPlayError("");
      }}
      onPause={(event) => {
        if (currentSlot === active.current && mounted.current && event.currentTarget.paused && !event.currentTarget.ended && !transition.current) intend(false);
      }}
      onVolumeChange={(event) => {
        if (currentSlot === active.current) volume.current = { volume: event.currentTarget.volume, muted: event.currentTarget.muted };
      }}
      onTimeUpdate={(event) => {
        if (currentSlot === active.current) setPosition((state.sentences[cursor.current]?.start ?? state.duration ?? 0) + event.currentTarget.currentTime);
      }}
      onEnded={(event) => {
        if (currentSlot !== active.current || !mounted.current || !event.currentTarget.ended) return;
        if (cursor.current < state.sentences.length - 1 || state.source_complete === false) select(cursor.current + 1);
        else intend(false);
      }} />)}
    <div className="media-toolbar"><button onClick={() => {
      if (wantsPlayback.current) {
        intend(false); players.current.forEach((player) => player?.pause());
      } else {
        intend(true); setBlocked(false); setPlayError("");
        const player = players.current[active.current];
        if (player?.ended && index === state.sentences.length - 1) select(0, 0, true);
        else start(player, active.current, true);
      }
    }}>{listening ? "Pause reading" : "Start reading"}</button>
    <button disabled={!ready} onClick={() => { intend(true); setBlocked(false); select(0, 0, true); }}>Replay lesson</button>
    <label>Speed <select aria-label="Speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
      {[.75, 1, 1.25, 1.5, 2].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}</select></label></div>
    <label className="audio-seek">Lesson position · {Math.floor(position)} / {Math.ceil(state.duration || 0)} seconds
      <input aria-label="Lesson position" type="range" min="0" max={state.duration || 0} step="0.1" value={Math.min(position, state.duration || 0)} disabled={!ready}
        onChange={(e) => {
          const seconds = Number(e.target.value);
          const next = state.sentences.findIndex((s) => s.duration && seconds >= s.start && seconds < s.start + s.duration);
          if (next >= 0) select(next, seconds - state.sentences[next].start, true);
        }} /></label>
    {(!clip || buffering) && <p role="status">{listening ? "Preparing a short reading buffer… Reading will continue automatically." : "Reading is paused. Audio preparation continues."}</p>}
    {blocked && <p role="status">Press Start reading to enable audio in this browser.</p>}
    {playError && <p role="alert">{playError}</p>}
    <details className="audio-transcript-panel"><summary>Transcript</summary>
    <div className="audio-transcript"><p>{state.sentences.map((s, n) => <React.Fragment key={s.id}>
      <span role="button" tabIndex={s.duration ? 0 : -1} aria-disabled={!s.duration}
        className={n === index ? "transcript-sentence speaking" : "transcript-sentence"}
        aria-current={n === index ? "true" : undefined} onClick={() => { if (s.duration) select(n, 0, true); }}
        onKeyDown={(event) => {
          if (s.duration && ["Enter", " "].includes(event.key)) { event.preventDefault(); select(n, 0, true); }
        }}>{s.spoken_text || (state.language === "en" ? s.text : "…")}</span>{" "}
    </React.Fragment>)}</p></div></details>
  </div>;
}

function Presentation({ deck, id }) {
  const [index, setIndex] = useState(0), [view, setView] = useState(null);
  const expanded = view !== null;
  const container = useRef(null), dialog = useRef(null), screen = useRef(null), slide = deck.slides[index];
  const wantsOpen = useRef(false);
  const wasFullscreen = useRef(false);
  function openPresentation(mode) {
    wantsOpen.current = true; setView(mode);
    if (!dialog.current.open) dialog.current.showModal();
    // Request in the click/key event so browser user activation is preserved.
    // A regular div is required: browsers do not fullscreen dialog elements.
    if (mode === "fullscreen" && screen.current?.requestFullscreen && document.fullscreenElement !== screen.current) {
      screen.current.requestFullscreen().catch(() => {}); // Full-viewport dialog remains available.
    }
  }
  function closePresentation() {
    wantsOpen.current = false;
    const finish = () => {
      if (wantsOpen.current) return;
      setView(null);
      if (dialog.current?.open) dialog.current.close();
    };
    if (document.fullscreenElement === screen.current) document.exitFullscreen().catch(() => {}).finally(finish);
    else finish();
  }
  useEffect(() => {
    if (expanded && !dialog.current.open) dialog.current.showModal();
    else if (!expanded && dialog.current.open) dialog.current.close();
  }, [expanded]);
  useEffect(() => {
    const element = dialog.current;
    const fullscreen = screen.current;
    function changed() {
      if (document.fullscreenElement === fullscreen) wasFullscreen.current = true;
      else if (wasFullscreen.current) { wasFullscreen.current = false; closePresentation(); }
    }
    document.addEventListener("fullscreenchange", changed);
    return () => {
      document.removeEventListener("fullscreenchange", changed);
      if (document.fullscreenElement === fullscreen) document.exitFullscreen().catch(() => {});
      if (element.open) element.close();
    };
  }, []);
  function navigate(delta) {
    (expanded ? screen.current : container.current)?.focus({ preventScroll: true });
    setIndex((n) => Math.max(0, Math.min(deck.slides.length - 1, n + delta)));
  }
  function key(event) {
    if (event.target.closest("input, select, textarea, [contenteditable=true]")) return;
    if (event.key === "ArrowRight") { event.preventDefault(); navigate(1); }
    if (event.key === "ArrowLeft") { event.preventDefault(); navigate(-1); }
  }
  function styledText(text) {
    return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/).map((part, n) =>
      part.startsWith("**") && part.endsWith("**") ? <strong key={n}>{part.slice(2, -2)}</strong> :
        part.startsWith("`") && part.endsWith("`") ? <code key={n}>{part.slice(1, -1)}</code> : part);
  }
  function frame(preview = false) {
    return <div className="slide-frame">
      <article className={preview ? "slide-canvas slide-preview" : "slide-canvas"}
        role={preview ? "button" : undefined} tabIndex={preview ? 0 : undefined}
        aria-label={preview ? "Open presentation" : undefined} aria-haspopup={preview ? "dialog" : undefined}
        onClick={preview ? () => openPresentation("wide") : undefined}
        onKeyDown={preview ? (event) => {
          if (["Enter", " "].includes(event.key)) { event.preventDefault(); openPresentation("wide"); }
        } : undefined}>
        <h2>{slide.title}</h2>
        {slide.layout === "visual" ? <div className="slide-teaching-layout">
          <div className="slide-concepts">{slide.points.map((point, n) => <section className="slide-concept" key={n}>
            <h3>{point.term}</h3>
            {point.kind === "code" ? <pre><code>{point.detail}</code></pre> : <p className={point.kind === "formula" ? "slide-formula" : ""}>{styledText(point.detail)}</p>}
          </section>)}</div>
          {slide.illustration && <SlideIllustration visual={slide.illustration} id={id} />}
        </div> : slide.blocks.map((block, n) => block.kind === "code" ? <pre key={n}><code>{block.text}</code></pre> :
          <p key={n} className={block.kind === "formula" ? "slide-formula" : ""}>{styledText(block.text)}</p>)}
      </article>
      <footer className="slide-navigation">
        <button type="button" aria-label="Previous slide" disabled={index === 0} onClick={() => navigate(-1)}><ChevronLeft aria-hidden="true" size={24} /></button>
        <output className="slide-page" aria-label="Slide number" aria-live="polite">{index + 1}</output>
        <button type="button" aria-label="Next slide" disabled={index === deck.slides.length - 1} onClick={() => navigate(1)}><ChevronRight aria-hidden="true" size={24} /></button>
      </footer>
    </div>;
  }
  return <div className="presentation" ref={container} tabIndex={-1} onKeyDown={key} aria-label="Presentation">
    <div className="presentation-actions"><button type="button" className="primary" onClick={() => openPresentation("fullscreen")}>Slide presentation</button></div>
    {!expanded && frame(true)}
    <dialog ref={dialog} className="presentation-dialog" data-view={view || "wide"} tabIndex={-1} aria-label={deck.title + " presentation"}
      onCancel={(event) => { event.preventDefault(); closePresentation(); }}
      onClose={() => {
        // A native close event can arrive after the learner reopens the slide.
        if (!wantsOpen.current) {
          setView(null);
          const focused = document.activeElement;
          if (focused === document.body || dialog.current?.contains(focused)) container.current?.focus({ preventScroll: true });
        }
      }}
      onClick={(event) => { if (event.target === event.currentTarget) closePresentation(); }}>
      <div className="presentation-screen" ref={screen} tabIndex={-1}>
      {expanded && <>
        <button type="button" className="presentation-close" aria-label="Close presentation" autoFocus onClick={closePresentation}><X size={20} aria-hidden="true" /></button>
        {frame()}
      </>}
      </div>
    </dialog>
  </div>;
}

function SlideIllustration({ visual, id }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [visual.asset]);
  const lines = (label) => {
    const words = label.split(/\s+/), result = [];
    for (let n = 0; n < words.length; n += 3) result.push(words.slice(n, n + 3).join(" "));
    return result;
  };
  const node = (x, y, label, root = false) => <g key={label + x + y}>
    <rect x={x - 76} y={y - 30} width="152" height="60" rx="14" fill={root ? "#176452" : "#e3f2e9"} stroke="#82b39e" />
    <text x={x} y={y - (lines(label).length - 1) * 8 + 5} textAnchor="middle" fill={root ? "white" : "#164c43"} fontSize="13">
      {lines(label).map((line, n) => <tspan x={x} dy={n ? 16 : 0} key={n}>{line}</tspan>)}
    </text></g>;
  const dsuNode = (x, y, label, root = false) => <g key={label + x}>
    <circle cx={x} cy={y} r="23" fill={root ? "#176452" : "#e3f2e9"} stroke="#82b39e" />
    <text x={x} y={y+5} textAnchor="middle" fill={root ? "white" : "#164c43"} fontSize="16">{label}</text></g>;
  const edge = (a, b, key) => <line key={key} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#70a28c" strokeWidth="3" />;
  return <figure className="slide-illustration" aria-label={visual.title}>
    <strong>{visual.kind === "pdf" ? "Illustration" : visual.title}</strong>
    {visual.kind === "pdf" ? failed ? <p>Illustration unavailable.</p> :
      <img src={`/api/documents/${id}/illustrations/${visual.asset}`} alt={visual.title} onError={() => setFailed(true)} /> :
      <svg viewBox="0 0 500 370" role="img" aria-label={visual.caption}>
        {visual.kind === "union_find" ? <>
          <text x="120" y="25" textAnchor="middle" fill="#316452" fontSize="16">Before</text>
          <text x="370" y="25" textAnchor="middle" fill="#316452" fontSize="16">After</text>
          {[[120,65],[120,145],[120,225]].map((p,n) => edge(p,[120,p[1]+80],"before"+n))}
          {[[285,270],[370,270],[455,270]].map((p,n) => edge([370,90],p,"after"+n))}
          {["R","C","B","A"].map((label,n) => dsuNode(120,65+n*80,label,n===0))}
          {dsuNode(370,90,"R",true)}
          {["A","B","C"].map((label,n) => dsuNode(285+n*85,270,label))}
          <text x="250" y="355" textAnchor="middle" fill="#526b60" fontSize="13">R is the representative root</text>
        </> : visual.kind === "process" ? <>
          {visual.nodes.slice(1).map((_, n) => edge([250,55+n*(290/Math.max(1,visual.nodes.length-1))+30],[250,55+(n+1)*(290/Math.max(1,visual.nodes.length-1))-30],n))}
          {visual.nodes.map((label,n) => node(250,55+n*(290/Math.max(1,visual.nodes.length-1)),label,n===0))}
        </> : <>
          {visual.nodes.map((_,n) => edge([250,60],[n%2 ? 380 : 120,180+Math.floor(n/2)*115],n))}
          {node(250,60,"Key ideas",true)}
          {visual.nodes.map((label,n) => node(n%2 ? 380 : 120,180+Math.floor(n/2)*115,label))}
        </>}
      </svg>}
    <figcaption>{visual.kind === "pdf" ? visual.title : visual.caption}</figcaption>
  </figure>;
}
