// Existing fetch/NDJSON transport, shared by PDF lessons and web supplements.
export async function streamLessonState(path, onState, signal) {
  const [route, query] = path.split("?", 2);
  const response = await fetch("/api/documents" + route + "/stream" + (query ? "?" + query : ""), { signal });
  if (!response.ok) throw Error("Could not connect to lesson progress. Please retry.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", finished = false;
  function receive(line) {
    if (!line.trim()) return;
    const state = JSON.parse(line);
    finished = !["queued", "waiting", "generating", "searching", "ranking", "preparing", "cancelling"].includes(state.status);
    onState(state);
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
    if (!finished) throw Error("Lesson progress was interrupted. Reopen the mode to reconnect.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
