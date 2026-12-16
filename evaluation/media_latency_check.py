"""Measure derived media without changing the active PDF library.

Uses a real saved lesson for slide/cache tests and real Piper for three native
speech samples. --scripts additionally exercises direct local Qwen narration.
No Tavily, PDF reindexing or generation of replacement PDF lessons is involved.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
from threading import Lock, RLock, Event, Thread
import time

import psutil
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import media_learning as media
from lesson_queue import LessonExecutor


def percentile(values):
    return sorted(values)[max(0, int(len(values)*.95+.999)-1)]


def run(use_scripts=False):
    report = {"methodology": "New formats have no before-implementation baseline. Real saved PDF lesson for slides and twenty backend cache reads; three short native-language samples for Piper; optional fresh direct Qwen teaching scripts. Isolated temporary artifacts, no web or PDF reindexing. Backend timings do not establish browser playback p95 or whole-module performance.", "speech": {}, "scripts": {}}
    candidate = next((p for p in (ROOT / "data").glob("*/lessons/*-easy-concise.json") if media.read(p).get("status") == "ready"), None)
    if candidate is None:
        raise RuntimeError("Prepare an Easy PDF lesson before running this benchmark.")
    saved = media.read(candidate)
    with tempfile.TemporaryDirectory(prefix="tutor-media-profile-") as temporary, LessonExecutor() as queue:
        directory = Path(temporary)
        service = media.MediaLessons(queue, Lock(), lambda *args: (directory, saved, "profile"), lambda *args: None, RLock())
        started = time.perf_counter()
        state = service.prepare("profile", "module", "easy", "slides")
        for _ in range(3000):
            state = service.get("profile", "module", "easy", "slides")
            if state["status"] in ("ready", "failed"):
                break
            time.sleep(.005)
        if state["status"] != "ready":
            raise RuntimeError(state.get("error", "Slides did not finish"))
        report["slides"] = {"lesson": saved["title"], "slide_count": len(state["deck"]["slides"]),
            "fresh_seconds": round(time.perf_counter()-started, 5), "timings": state["timings"]}
        latencies = []
        for _ in range(20):
            started = time.perf_counter()
            service.get("profile", "module", "easy", "slides")
            latencies.append(time.perf_counter()-started)
        report["slides"].update(cache_reads=20, cache_median_ms=round(statistics.median(latencies)*1000, 3), cache_p95_ms=round(percentile(latencies)*1000, 3))
        speech = media.PiperSpeech()
        samples = {"en": "Find follows parent pointers to the root.",
                   "te": "మూలాన్ని కనుగొనడానికి పేరెంట్ లింకులను అనుసరించండి.",
                   "hi": "मूल खोजने के लिए पैरेंट लिंक का अनुसरण करें।"}
        for language, text in samples.items():
            target = directory / f"{language}.wav"
            started = time.perf_counter()
            speech.synthesize(text, language, target)
            elapsed = time.perf_counter()-started
            report["speech"][language] = {"fresh_seconds_including_voice_load": round(elapsed, 4),
                                         "audio_seconds": round(media.wav_duration(target), 4)}
        if use_scripts:
            for language in ("te", "hi"):
                started = time.perf_counter()
                try:
                    narration = media.teaching_script([dict(id="speech", text=samples["en"])], language, "easy", "Find").segments[0].text
                    report["scripts"][language] = {"status": "validated", "fresh_seconds": round(time.perf_counter()-started, 4), "text": narration,
                        "human_review": "Not performed; script/anchor validation only."}
                except (ValueError, media.gen.GenerationError) as exc:
                    report["scripts"][language] = {"status": "failed", "seconds": round(time.perf_counter()-started, 4), "error": str(exc)}
        # End-to-end derivative cache and first playable audio, real Piper.
        short = dict(saved, title="Find audio sample", parts=[dict(heading="Find", explanation=samples["en"], sources=[], supplements=[])])
        service.context = lambda *args: (directory, short, "profile")
        started = time.perf_counter()
        state = service.prepare("profile", "module", "easy", "audio")
        for _ in range(3000):
            state = service.get("profile", "module", "easy", "audio")
            if state["status"] in ("ready", "failed"):
                break
            time.sleep(.005)
        if state["status"] != "ready":
            raise RuntimeError(state.get("error", "Audio did not finish"))
        report["audio"] = {"sample_only": True, "fresh_seconds": round(time.perf_counter()-started, 4), "timings": state["timings"]}
        latencies = []
        for _ in range(20):
            started = time.perf_counter()
            service.get("profile", "module", "easy", "audio")
            latencies.append(time.perf_counter()-started)
        report["audio"].update(cache_reads=20, cache_median_ms=round(statistics.median(latencies)*1000, 3), cache_p95_ms=round(percentile(latencies)*1000, 3))
        report["backend_rss_mib"] = round(psutil.Process().memory_info().rss / 1024**2, 1)
    return report


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "media_latency_latest.json")
    arguments = parser.parse_args()
    stopped, peak = Event(), [0]
    def sample_memory():
        while not stopped.is_set():
            peak[0] = max(peak[0], psutil.Process().memory_info().rss)
            stopped.wait(.05)
    sampler = Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        result = run(arguments.scripts)
    finally:
        stopped.set()
        sampler.join()
    result["backend_peak_rss_mib"] = round(peak[0] / 1024**2, 1)
    arguments.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
