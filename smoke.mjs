// Run from the project root with Node 22+ on Windows.
import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve, dirname, basename } from "node:path";
import { createServer } from "vite";
import assert from "node:assert/strict";

const root = await mkdtemp(join(tmpdir(), "tutor-test-"));
const backend = spawn(
  ".venv/Scripts/python.exe",
  [
    "-c",
    `
import os,sys,uvicorn
from pathlib import Path
import main
from test_app import pdf
main.ROOT=Path(sys.argv[1])
def fixture(schema, task, batch, **options):
    ids = [batch[0]['id']]
    if schema == main.gen.Answer:
        return schema(answer='Study atoms.', chunk_ids=ids)
    if issubclass(schema, main.gen.LessonPart):
        level = next(name for name in ('easy', 'intermediate', 'expert') if 'Write a '+name+' lesson' in task)
        import time
        time.sleep(0.6)
        field = main.learning.FORMATS[level][1]
        return schema(explanation=level.title()+' explains atoms.', chunk_ids=ids,
                      **{field: level.title()+' teaching detail.'},
                      supplements=[dict(kind='analogy',text='Imagine little building blocks.')] if level=='easy' else [])
    return schema(title='Atoms', definition='A subject', explanation='Study atoms.',
                  key_concepts=['atoms'], subtopics=[], examples=[], chunk_ids=ids)
main.gen.generate = fixture
def stream_fixture(question, chunks, history=None):
    yield dict(type="answer", answer="Study")
    import time
    time.sleep(0.5)
    yield dict(type="done", answer="Study atoms.", sources=chunks[:2])
main.gen.stream_answer = stream_fixture
(main.ROOT/'demo.pdf').write_bytes(pdf('atoms'))
uvicorn.run(main.app, port=8019, log_level='warning')
`,
    root,
  ],
  { stdio: "inherit", env: { ...process.env, HF_HUB_OFFLINE: "1" } },
);
let vite, browser;
try {
  for (let n = 0; n < 120; n++) {
    if (backend.exitCode !== null) throw Error("Backend exited");
    if (await fetch("http://127.0.0.1:8019/docs").catch(() => false)) break;
    await new Promise((r) => setTimeout(r, 1000));
  }
  vite = await createServer({
    server: { port: 5189, proxy: { "/api": "http://127.0.0.1:8019" } },
  });
  await vite.listen();
  browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage();
  page.on("pageerror", console.error);
  page.on("console", (msg) => {
    if (msg.type() === "error") console.error(msg.text());
  });
  await page.goto(vite.resolvedUrls.local[0]);
  await page.getByText(/Your library is empty/).waitFor();
  await page.locator("input[type=file]").setInputFiles(join(root, "demo.pdf"));
  await page.getByText("ready", { exact: true }).waitFor({ timeout: 180000 });
  assert.equal(await page.locator("nav").getByRole("button", { name: "Retrieval Explorer" }).count(), 0);
  assert.equal(await page.locator("nav").getByRole("button", { name: "Evaluation" }).count(), 0);
  await page.getByRole("button", { name: "Retrieval Explorer" }).click();
  await page.getByPlaceholder("Search passages…").fill("atoms");
  const search = page.waitForResponse((r) => r.url().endsWith("/search") && r.request().method() === "POST");
  await page.getByText("Search", { exact: true }).click();
  const response = await search;
  assert.equal(response.request().postDataJSON().k, 10);
  const { hybrid } = await response.json();
  await page.locator("article p").first().waitFor();
  assert.equal(await page.getByText(/^(semantic|keyword|hybrid)$/i).count(), 0);
  assert.deepEqual(await page.locator("article").allTextContents(), hybrid.map((hit) => hit.text));
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.getByRole("button", { name: "Dashboard" }).click();

  await page.getByText("ready", { exact: true }).waitFor();
  await page.getByText("Open", { exact: true }).click();
  await page.locator("summary").first().click();
  await page.getByText("Expand with Qwen").first().click();
  await page.getByText("A subject").first().waitFor();
  await page.getByText("Expand all (1)").click();
  await page.getByText("Expand all (1)").waitFor({state:"detached"});
  const downloaded = page.waitForEvent("download");
  await page.getByText("Download JSON").click();
  const file = await (await downloaded).path();
  assert.equal(JSON.parse(await readFile(file, "utf8")).modules.length, 2);
  const sidebar = page.locator("nav");
  await sidebar.getByRole("button", { name: "demo.pdf", exact: true }).click();
  await sidebar.getByRole("button", { name: "Chapter 1", exact: true }).click();
  await page.getByRole("region", { name: "PDF excerpt", exact: true }).waitFor();
  await page.getByRole("link", { name: "Open PDF page 1", exact: true }).waitFor();
  for (const level of ["Easy", "Intermediate", "Expert"]) {
    await page.getByRole("tab", { name: level, exact: true }).click();
    await page.getByText(level + " explains atoms.", { exact: true }).waitFor();
    await page.getByText(level + " teaching detail.", { exact: true }).waitFor();
  }
  await page.getByRole("tab", { name: "Easy", exact: true }).click();
  await page.getByText("Easy explains atoms.", { exact: true }).waitFor();
  await page.getByText("Generated analogy", { exact: true }).waitFor();
  assert.equal(await page.getByRole("button", { name: "Generate lesson" }).count(), 0);
  await page.getByText("PDF sources", { exact: false }).click();
  const sourceLink = page.getByRole("link", { name: /Page 1/ });
  assert.match(await sourceLink.getAttribute("href"), /\/pages\/1\/image$/);
  const currentURL = page.url();
  const existingPages = page.context().pages().length;
  const pdfPopups = [];
  page.on("popup", (popup) => pdfPopups.push(popup));
  await sourceLink.click();
  const viewer = page.getByRole("dialog", { name: /PDF page 1/ });
  await viewer.waitFor();
  await viewer.getByRole("img", { name: "Original PDF page 1" }).waitFor();
  await page.waitForFunction(() => document.querySelector("dialog[open] img")?.naturalWidth > 0);
  assert.equal(page.context().pages().length, existingPages);
  assert.equal(page.url(), currentURL);
  await viewer.getByRole("button", { name: "Close PDF page" }).click();
  await viewer.waitFor({ state: "hidden" });
  assert.equal(await sourceLink.evaluate((link) => link === document.activeElement), true);
  await page.getByRole("button", { name: "AI Tutor" }).click();
  await page.getByPlaceholder(/Ask about/).fill("atoms");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await page.getByText("Study", { exact: true }).waitFor();
  await page.getByText("Study atoms.").waitFor();
  await page.locator("summary").first().click();
  await page.locator("details p").first().waitFor();
  await page.locator("details img").first().waitFor();
  await page.waitForFunction(() => {
    const image = document.querySelector("details img");
    return image && image.complete && image.naturalWidth > 0;
  });
  const tutorPages = page.getByRole("link", { name: "Open original PDF page" });
  const firstPage = await tutorPages.first().getAttribute("href");
  await tutorPages.first().click();
  await page.getByRole("dialog").waitFor();
  await page.keyboard.press("Escape");
  await page.getByRole("dialog").waitFor({ state: "hidden" });
  await page.locator("details").nth(1).locator("summary").click();
  const secondPage = await tutorPages.nth(1).getAttribute("href");
  assert.notEqual(secondPage, firstPage);
  await tutorPages.nth(1).click();
  const secondViewer = page.getByRole("dialog");
  await secondViewer.getByRole("img").waitFor();
  assert.equal(await secondViewer.getByRole("img").getAttribute("src"), secondPage);
  await page.getByRole("button", { name: "Close PDF page" }).click();
  assert.equal(pdfPopups.length, 0);
  assert.equal(page.context().pages().length, existingPages);
  await page.getByPlaceholder(/Ask about/).fill("Give me more new examples");
  const followup = page.waitForResponse((r) => r.url().endsWith("/chat/stream"));
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  const reply = await followup;
  const body = reply.request().postDataJSON();
  assert.equal(body.history.length, 1);
  assert.ok(body.history[0].source_ids.length);
  assert.equal("use_web" in body, false);
  const events = (await reply.text()).trim().split("\n").map(JSON.parse);
  assert.equal(events[0].type, "sources");
  assert.equal(events.at(-1).sources[0].url, undefined);
  assert.equal(await page.getByRole("checkbox", { name: "Search the web" }).count(), 0);
  await page.getByRole("button", { name: "Dashboard", exact: true }).click();
  await page.getByRole("button", { name: "Evaluation", exact: true }).click();
  await page.getByText("No evaluation has been recorded for this PDF.", { exact: false }).waitFor();
  await page.getByRole("button", { name: "Dashboard" }).click();
  page.on("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Delete demo.pdf" }).click();
  await page.getByText(/Your library is empty/).waitFor();
  console.log("Browser upload, search, mobile width and deletion passed");
} finally {
  await browser?.close();
  await vite?.close();
  if (backend.exitCode === null)
    await new Promise((resolve) => {
      backend.once("exit", resolve);
      backend.kill();
    });
  assert.equal(dirname(resolve(root)), resolve(tmpdir()));
  assert.match(basename(root), /^tutor-test-[a-zA-Z0-9]+$/);
  await rm(root, { recursive: true, force: true, maxRetries: 4 });
}
