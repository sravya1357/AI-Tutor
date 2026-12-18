// Real browser + FastAPI + real English Piper; deterministic Qwen fixtures only.
import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createServer } from "vite";
import assert from "node:assert/strict";

const root = await mkdtemp(join(tmpdir(), "tutor-media-"));
const python = process.env.TUTOR_PYTHON || (process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python");
const backend = spawn(python, ["-c", `
import sys,time,uvicorn
from threading import Event
from pathlib import Path
import main
import media_learning
from test_app import LocalTestEncoder,pdf
main.ROOT=Path(sys.argv[1])
main.rag.encoder=LocalTestEncoder
audio_gate=Event()
remaining_audio_gate=Event()
section_gate=Event()
expert_calls=0
speech=media_learning.PiperSpeech.synthesize
audio_calls=[]
def progressive_speech(self,text,language,target):
    if text in ("Let us understand this idea.", "ఈ విషయాన్ని అర్థం చేసుకుందాం.", "आइए इस विचार को समझते हैं।"):
        return speech(self,text,language,target)
    audio_calls.append(text)
    if len(audio_calls)==2:
        audio_gate.wait(30)
    if len(audio_calls)==3:
        remaining_audio_gate.wait(30)
    return speech(self,text,language,target)
media_learning.PiperSpeech.synthesize=progressive_speech
@main.app.post('/__smoke/release_audio')
def release_audio():
    audio_gate.set()
    return {'released':True}
@main.app.post('/__smoke/release_remaining_audio')
def release_remaining_audio():
    remaining_audio_gate.set()
    return {'released':True}
@main.app.post('/__smoke/release_section')
def release_section():
    section_gate.set()
    return {'released':True}
original_plan=main.learning.plan
def section_plan(module,chunks,level,retrieve):
    if level=='expert':
        return [dict(topic_index=0,heading=heading,chunks=chunks) for heading in ('First audio section','Second audio section')]
    return original_plan(module,chunks,level,retrieve)
main.learning.plan=section_plan
def fixture(schema,task,batch,**options):
    global expert_calls
    if schema is media_learning.TeachingScript:
        prefix='ఉదాహరణ అర్థం చేసుకుందాం. ' if 'Telugu' in task else 'आइए समझते हैं। ' if 'Hindi' in task else ''
        return schema(segments=[dict(id=s['id'],text=prefix+s['text']) for s in batch],chunk_ids=[s['id'] for s in batch])
    if issubclass(schema, main.gen.LessonPart):
        level=next(name for name in ('easy','intermediate','expert') if 'Write a '+name+' lesson' in task)
        if level=='expert':
            expert_calls+=1
            if expert_calls==2:
                section_gate.wait(30)
        explanation='Find follows parent pointers to the representative root. Path compression shortens future traversals. Union by rank balances trees.'
        if level=='intermediate':
            explanation+=' A representative identifies the set containing an element and lets membership queries compare two roots.'
            explanation+=' Parent links encode a rooted tree, and a root stores a link to itself to mark the stopping condition.'
            explanation+=' Before compression, the search follows every parent link on the current path until it reaches the representative.'
            explanation+=' After locating the representative, compression redirects the visited nodes to that same root without changing set membership.'
            explanation+=' Repeated queries can then use shorter paths, while union operations continue to connect representatives of separate sets.'
            explanation+=' The performance benefit concerns later operations as well as the traversal performed by the current call.'
        return schema(explanation=explanation,
            chunk_ids=[batch[0]['id']], **{main.learning.FORMATS[level][1]:level.title()+' teaching detail.'},supplements=[])
    raise RuntimeError('Unexpected generation in media smoke test')
main.gen.generate=fixture
(main.ROOT/'demo.pdf').write_bytes(pdf('Union Find'))
uvicorn.run(main.app,host='127.0.0.1',port=8029,log_level='warning')
`, root], { stdio: "inherit", env: { ...process.env, AUDIO_TRANSLATION_BACKEND: "qwen", HF_HUB_OFFLINE: "1", PIPER_VOICE_DIR: resolve("data/voices") } });
let vite, browser;
try {
  for (let n = 0; n < 60; n++) {
    if (backend.exitCode !== null) throw Error("Backend exited");
    if (await fetch("http://127.0.0.1:8029/docs").catch(() => false)) break;
    await new Promise((r) => setTimeout(r, 500));
  }
  vite = await createServer({ server: { host: "127.0.0.1", port: 5199, proxy: { "/api": "http://127.0.0.1:8029" } } });
  await vite.listen();
  browser = await chromium.launch({ headless: true, ...(process.env.TUTOR_BROWSER ? { executablePath: process.env.TUTOR_BROWSER } : {}) });
  const page = await browser.newPage();
  const errors = [];
  await page.addInitScript(() => {
    window.audioEvents = [];
    for (const type of ["play", "pause", "ended"]) document.addEventListener(type, (event) => {
      if (event.target.tagName === "AUDIO") window.audioEvents.push({ type, src: event.target.getAttribute("src"), at: performance.now() });
    }, true);
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("http://127.0.0.1:5199");
  await page.locator("input[type=file]").setInputFiles(join(root, "demo.pdf"));
  await page.getByText("ready", { exact: true }).waitFor();
  await page.getByText("Open", { exact: true }).click();
  assert.equal(await page.locator('[aria-label="Knowledge documents"]').count(), 0);
  assert.equal(await page.getByRole('button', { name: 'Knowledge', exact: true }).getAttribute('aria-expanded'), 'true');
  for (const name of ['Text','Audio','Slide presentations']) {
    const choice = page.getByRole('button', { name, exact: true });
    assert.equal(await choice.getAttribute('aria-expanded'), null);
  }
  assert.equal(await page.getByRole('button', { name: 'Text', exact: true }).getAttribute('aria-pressed'), 'true');
  const listedModules = await page.locator('.module-card').count();
  assert.ok(listedModules > 0);
  await page.getByRole('button', { name: 'Audio', exact: true }).click();
  assert.equal(await page.locator('.module-card').count(), listedModules);
  await page.getByRole('button', { name: 'Text', exact: true }).click();
  await page.locator(".module-card").first().click();
  await page.getByRole("tab", { name: "Intermediate", exact: true }).click();
  await page.getByText("Intermediate teaching detail.", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Audio", exact: true }).click();
  assert.equal(await page.getByRole("tab", { name: "Intermediate" }).getAttribute("aria-selected"), "true");
  const audio = page.locator(".audio-lesson audio[controls]");
  // The second synthesis is held: the first sentence waits for its short
  // look-ahead reserve, then starts before the full recording is prepared.
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.readyState >= 1);
  assert.equal(await audio.evaluate((element) => element.paused), true);
  assert.equal(await page.getByText("Download WAV", { exact: true }).count(), 0);
  await page.request.post("http://127.0.0.1:8029/__smoke/release_audio");
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.currentTime > .1);
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.getAttribute('src')?.endsWith('/1.wav') && document.querySelector('.audio-lesson audio[controls]').currentTime > .1);
  await page.locator('.audio-lesson[data-playback-state="buffering"]').waitFor();
  await page.getByRole("button", { name: "Pause reading", exact: true }).click();
  await page.request.post("http://127.0.0.1:8029/__smoke/release_remaining_audio");
  await page.getByText("Download WAV", { exact: true }).waitFor({ timeout: 30000 });
  const wav = await page.request.get(new URL(await page.getByText("Download WAV", { exact: true }).getAttribute("href"), page.url()).href);
  assert.equal((await wav.body()).subarray(0, 4).toString(), "RIFF");
  assert.equal(await audio.evaluate((element) => element.paused), true);
  await page.getByRole("button", { name: "Start reading", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.currentTime > .1);
  await audio.evaluate((element) => { element.volume = .1; element.muted = false; });
  await page.getByLabel("Speed", { exact: true }).selectOption("1.5");
  assert.equal(await audio.evaluate((a) => a.playbackRate), 1.5);
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.getAttribute('src')?.endsWith('/3.wav') && document.querySelector('.audio-lesson audio[controls]').currentTime > .1);
  assert.equal(await audio.evaluate((a) => a.volume), .1);
  const handoff = await page.evaluate(() => {
    const end = window.audioEvents.find((e) => e.type === 'ended' && e.src?.endsWith('/2.wav'));
    const play = window.audioEvents.find((e) => e.type === 'play' && e.src?.endsWith('/3.wav') && e.at >= end?.at);
    return end && play ? play.at - end.at : null;
  });
  assert.ok(handoff !== null && handoff < 250, `Preloaded handoff took ${handoff} ms`);
  await audio.evaluate((element) => element.pause());
  await page.getByRole("button", { name: "Start reading", exact: true }).waitFor();
  assert.equal(await page.locator('.audio-transcript-panel').getAttribute('open'), null);
  await page.locator('.audio-transcript-panel summary').click();
  await page.locator('.audio-transcript [role="button"]').nth(1).click();
  assert.equal(await page.locator(".audio-transcript .speaking").textContent(), "Find follows parent pointers to the representative root.");
  assert.equal(await page.locator('.audio-transcript a').count(), 0);
  assert.ok(!/PDF page/i.test(await page.locator('.audio-transcript').textContent()));
  const transcriptStyle = await page.locator('.audio-transcript p').evaluate((element) => {
    const style = getComputedStyle(element);
    return { spacing: parseFloat(style.lineHeight) / parseFloat(style.fontSize), margin: style.margin, whiteSpace: style.whiteSpace };
  });
  assert.ok(transcriptStyle.spacing <= 1.5);
  assert.equal(transcriptStyle.margin, '0px');
  assert.equal(transcriptStyle.whiteSpace, 'normal');
  for (const language of ["te", "hi"]) {
    await page.getByLabel("Audio language", { exact: true }).selectOption(language);
    assert.equal(await page.getByLabel("Audio language", { exact: true }).inputValue(), language);
  }
  const previousPlayers = await page.locator('.audio-lesson audio').elementHandles();
  await page.getByRole("button", { name: "Slide presentations", exact: true }).click();
  for (const player of previousPlayers) assert.equal(await player.evaluate((element) => element.paused), true);
  await page.locator(".slide-canvas").waitFor();
  assert.equal(await page.locator("audio").count(), 0);
  assert.equal(await page.getByRole("tab", { name: "Intermediate" }).getAttribute("aria-selected"), "true");
  const requests = [];
  page.on("request", (r) => { if (r.method() === "POST") requests.push(r.url()); });
  const preview = page.locator('.slide-canvas');
  assert.ok(await preview.locator('.slide-concept').count() > 0);
  assert.equal(await preview.locator('.slide-illustration svg, .slide-illustration img').count(), 1);
  const fullText = await preview.textContent();
  const previewWidth = (await preview.boundingBox()).width;
  const viewer = page.locator('.presentation-dialog[open]');
  await preview.click();
  await viewer.waitFor();
  assert.equal(await viewer.getAttribute('data-view'), 'wide');
  assert.equal(await page.evaluate(() => document.fullscreenElement === null), true);
  assert.ok((await viewer.boundingBox()).width > previewWidth);
  assert.ok((await viewer.boundingBox()).width < await page.evaluate(() => innerWidth));
  assert.equal(await viewer.locator('.slide-canvas').textContent(), fullText);
  await page.screenshot({ path: '/tmp/tutor-slide-wide-desktop.png' });
  await viewer.getByRole('button', { name: 'Close presentation', exact: true }).click();
  await page.locator('.slide-preview').waitFor();
  await page.getByRole('button', { name: 'Slide presentation', exact: true }).click();
  await viewer.waitFor();
  assert.equal(await viewer.getAttribute('data-view'), 'fullscreen');
  await page.waitForFunction(() => document.fullscreenElement?.classList.contains('presentation-screen'));
  await page.screenshot({ path: '/tmp/tutor-slide-fullscreen-desktop.png' });
  assert.ok((await viewer.boundingBox()).width > previewWidth);
  assert.equal(await viewer.locator('.slide-canvas').textContent(), fullText);
  assert.equal(await viewer.locator('details, progress, a').count(), 0);
  assert.equal(await page.locator('.slide-thumbnails').count(), 0);
  assert.equal(await viewer.locator('.slide-page').textContent(), '1');
  const footer = await viewer.locator('.slide-navigation').boundingBox();
  const number = await viewer.locator('.slide-page').boundingBox();
  assert.ok(Math.abs(footer.x + footer.width / 2 - number.x - number.width / 2) < 2);
  await viewer.getByRole('button', { name: 'Next slide', exact: true }).click();
  assert.equal(await viewer.locator('.slide-page').textContent(), '2');
  await page.keyboard.press('ArrowLeft');
  await page.waitForFunction(() => document.querySelector('.presentation-dialog[open] .slide-page')?.textContent === '1');
  assert.equal(await viewer.locator('.slide-page').textContent(), '1');
  assert.equal(await viewer.getByRole('button', { name: 'Previous slide', exact: true }).isDisabled(), true);
  await page.keyboard.press('Escape');
  await page.locator('.presentation-dialog[open]').waitFor({ state: 'detached' });
  await page.getByRole('button', { name: 'Open presentation', exact: true }).press('Enter');
  await viewer.waitFor();
  assert.equal(await viewer.getAttribute('data-view'), 'wide');
  assert.equal(await page.evaluate(() => document.fullscreenElement === null), true);
  await viewer.getByRole('button', { name: 'Next slide', exact: true }).click();
  await viewer.getByRole('button', { name: 'Close presentation', exact: true }).click();
  await page.locator('.slide-preview').waitFor();
  assert.equal(await page.evaluate(() => document.fullscreenElement === null), true);
  assert.equal(await page.locator('.slide-page').textContent(), '2');
  await page.getByRole('button', { name: 'Previous slide', exact: true }).click();
  assert.equal(requests.length, 0);
  const pptx = await page.request.get(new URL(await page.getByText("Download PowerPoint", { exact: true }).getAttribute("href"), page.url()).href);
  assert.equal((await pptx.body()).subarray(0, 2).toString(), "PK");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Open presentation', exact: true }).click();
  await viewer.waitFor();
  assert.ok((await viewer.boundingBox()).width <= 390);
  await page.screenshot({ path: '/tmp/tutor-presentation-wide.png' });
  await viewer.getByRole('button', { name: 'Close presentation', exact: true }).click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.getByRole("button", { name: "Text", exact: true }).click();
  await page.getByText("Intermediate teaching detail.", { exact: true }).waitFor();
  assert.equal(await page.getByRole("tab", { name: "Intermediate" }).getAttribute("aria-selected"), "true");
  await page.evaluate(() => {
    const original = HTMLMediaElement.prototype.play;
    window.blockAutoPlayback = true;
    HTMLMediaElement.prototype.play = function () {
      return window.blockAutoPlayback ? Promise.reject(new DOMException('Autoplay requires a gesture', 'NotAllowedError')) : original.call(this);
    };
  });
  await page.getByRole("button", { name: "Audio", exact: true }).click();
  await page.getByText("Press Start reading to enable audio in this browser.", { exact: true }).waitFor();
  await page.evaluate(() => { window.blockAutoPlayback = false; });
  await page.getByRole("button", { name: "Start reading", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.currentTime > 0);
  await page.getByRole("button", { name: "Text", exact: true }).click();
  await page.getByText("Intermediate teaching detail.", { exact: true }).waitFor();
  const timings = { slides: [], audio: [] };
  for (let n = 0; n < 20; n++) {
    let started = performance.now();
    await page.getByRole("button", { name: "Slide presentations", exact: true }).click();
    await page.locator(".slide-canvas").waitFor();
    timings.slides.push(performance.now() - started);
    started = performance.now();
    await page.getByRole("button", { name: "Audio", exact: true }).click();
    await page.waitForFunction(() => document.querySelector(".audio-lesson audio[controls]")?.currentTime > 0);
    timings.audio.push(performance.now() - started);
    await page.getByRole("button", { name: "Text", exact: true }).click();
    await page.getByText("Intermediate teaching detail.", { exact: true }).waitFor();
  }
  const report = { methodology: "Twenty prepared-format switches per format in a local browser; isolated fixture PDF/Qwen lessons with real English Piper. Audio measures click to automatic playback time advancing; slides measure click to visible deck. A synthesis gate verifies playback before completion and pause during underrun. This is not a production whole-module latency guarantee.", runs: 20, p95_ms: {}, preloaded_sentence_handoff_ms: Math.round(handoff) };
  for (const key of Object.keys(timings)) report.p95_ms[key] = Math.round(timings[key].sort((a, b) => a - b)[18]);
  // A new Expert lesson has two source sections. Hold the second text call
  // until the first section has actually been spoken, not merely synthesized.
  await page.getByRole("button", { name: "Audio", exact: true }).click();
  await page.getByRole("tab", { name: "Expert", exact: true }).click();
  await page.locator('.audio-lesson[data-source-complete="false"]').waitFor();
  await page.waitForFunction(() => document.querySelector('.audio-lesson audio[controls]')?.currentTime > .1);
  const firstSectionPlayer = await audio.elementHandle();
  const firstSectionArtifact = await page.locator('.audio-lesson').getAttribute('data-artifact-id');
  const firstSectionSentences = await page.locator('.audio-transcript [role="button"]').count();
  assert.equal(await page.getByText('Download WAV', { exact: true }).count(), 0);
  await page.locator('.audio-lesson[data-playback-state="buffering"]').waitFor({ timeout: 20000 });
  const heldPosition = await page.getByLabel('Lesson position', { exact: true }).inputValue();
  await page.request.post('http://127.0.0.1:8029/__smoke/release_section');
  await page.waitForFunction((index) => {
    const player = document.querySelector('.audio-lesson audio[controls]');
    return player?.getAttribute('src')?.endsWith(`/${index}.wav`) && player.currentTime > .1;
  }, firstSectionSentences);
  await page.getByText('Download WAV', { exact: true }).waitFor();
  assert.equal(await page.locator('.audio-lesson').getAttribute('data-artifact-id'), firstSectionArtifact);
  assert.equal(await firstSectionPlayer.evaluate((element) => element.isConnected), true);
  assert.equal(await page.locator('.audio-transcript [role="button"]').count(), firstSectionSentences * 2);
  assert.ok(Number(await page.getByLabel('Lesson position', { exact: true }).inputValue()) >= Number(heldPosition));
  report.section_streaming = { playback_before_lesson_complete: true, append_without_restart: true, automatic_resume_between_sections: true };
  await writeFile("evaluation/media_browser_latest.json", JSON.stringify(report, null, 2) + "\n");
  // Selecting a sidebar format applies to the next module, with no child dropdowns.
  await page.getByRole('button', { name: 'All modules', exact: true }).click();
  await page.getByRole('button', { name: 'Audio', exact: true }).click();
  await page.locator('.module-card').first().click();
  await page.locator('.audio-lesson').waitFor();
  assert.equal(await page.getByRole('button', { name: 'Audio', exact: true }).getAttribute('aria-pressed'), 'true');
  await page.getByRole('button', { name: 'All modules', exact: true }).click();
  await page.getByRole('button', { name: 'Slide presentations', exact: true }).click();
  await page.locator('.module-card').first().click();
  await page.locator('.slide-canvas').waitFor();
  assert.equal(await page.locator('.audio-lesson').count(), 0);
  await page.getByRole('button', { name: 'Knowledge', exact: true }).click();
  await page.locator('.module-card').first().waitFor();
  assert.equal(await page.getByRole('button', { name: 'Knowledge', exact: true }).getAttribute('aria-expanded'), 'false');
  await page.getByRole('button', { name: 'Knowledge', exact: true }).click();
  assert.equal(await page.locator('[aria-label="Knowledge documents"]').count(), 0);
  // Restore a deleted PDF through the History UI without losing prepared media.
  await page.setViewportSize({ width: 1280, height: 800 });
  const library = await (await page.request.get('http://127.0.0.1:8029/api/documents')).json();
  const restoredId = library[0].id;
  assert.ok((await page.request.delete(`http://127.0.0.1:8029/api/documents/${restoredId}`)).ok());
  await page.getByRole('button', { name: 'History', exact: true }).click();
  await page.getByRole('button', { name: 'Restore PDF', exact: true }).waitFor();
  await page.getByRole('button', { name: 'Restore PDF', exact: true }).click();
  await page.getByText('ready', { exact: true }).waitFor();
  const restoredLibrary = await (await page.request.get('http://127.0.0.1:8029/api/documents')).json();
  assert.ok(restoredLibrary.some(doc => doc.id === restoredId));
  assert.deepEqual(await (await page.request.get('http://127.0.0.1:8029/api/documents/history')).json(), []);
  // History page actions remain available without listing PDFs in the sidebar.
  assert.ok((await page.request.delete(`http://127.0.0.1:8029/api/documents/${restoredId}`)).ok());
  await page.getByRole('button', { name: 'History', exact: true }).click();
  await page.locator('.history-row .history-remove').waitFor();
  page.once('dialog', dialog => dialog.dismiss());
  await page.locator('.history-row .history-remove').click();
  assert.equal((await (await page.request.get('http://127.0.0.1:8029/api/documents/history')).json()).length, 1);
  page.once('dialog', dialog => dialog.accept());
  await page.locator('.history-row .history-remove').click();
  await page.getByText('PDF permanently removed from History.', { exact: true }).waitFor();
  assert.equal(await page.locator('aside a[href*="/pdf"], aside .knowledge-tree, aside .history-pdf').count(), 0);
  assert.equal(await page.locator('.history-row').count(), 0);
  assert.equal((await page.request.get(`http://127.0.0.1:8029/api/documents/history/${restoredId}/pdf`)).status(), 404);
  assert.deepEqual(errors, []);
  console.log("Media browser smoke passed: navigation, preserved mode, real audio playback, speed/seek, language controls, silent slides, exports and mobile width.");
} finally {
  await browser?.close();
  await vite?.close();
  backend.kill();
  await new Promise((r) => backend.exitCode !== null ? r() : backend.once("exit", r));
  await rm(root, { recursive: true, force: true });
}
