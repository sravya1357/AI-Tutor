"""Actual local Qwen/Piper audio measurement; no search, downloads or PDF changes."""
import json
import sys
import tempfile
import time
from pathlib import Path
from threading import Event, Lock, RLock, Thread

import psutil
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / '.env')
import media_learning as media
from lesson_queue import LessonExecutor


def run():
    report = dict(methodology="Real local Qwen3 with think:false and installed Piper voices; isolated two-sentence Union-Find lesson, English Easy / Telugu Intermediate / Hindi Expert. No translation, search or replacement PDF generation. One fresh run per language; twenty saved-cache reads. RSS sampled every 0.2s; Ollama RSS sums its processes and can double-count shared pages. No human pronunciation or bilingual semantic review.", languages={})
    stop = Event()
    memory = dict(python_peak_rss_mib=0, ollama_processes_peak_rss_mib=0, system_peak_used_mib=0)
    def sample():
        while not stop.is_set():
            memory['python_peak_rss_mib'] = max(memory['python_peak_rss_mib'], psutil.Process().memory_info().rss/2**20)
            ollama = 0
            for p in psutil.process_iter(['name', 'memory_info']):
                try:
                    if 'ollama' in p.info['name'].lower(): ollama += p.info['memory_info'].rss/2**20
                except (psutil.NoSuchProcess, psutil.AccessDenied): pass
            memory['ollama_processes_peak_rss_mib'] = max(memory['ollama_processes_peak_rss_mib'], ollama)
            memory['system_peak_used_mib'] = max(memory['system_peak_used_mib'], psutil.virtual_memory().used/2**20)
            stop.wait(.2)
    worker = Thread(target=sample, daemon=True); worker.start()
    saved = dict(version='audio-profile-v1', title='Union-Find', status='ready', parts=[dict(heading='Find', explanation='Find follows parent pointers to the root. Path compression redirects visited nodes to the root.', sources=[dict(id='pdf-1', page=1, heading='Union-Find')], supplements=[])])
    calls = []
    outputs = []
    original = media.gen.generate
    def generate(*args, **kwargs):
        calls.append(dict(schema=args[0].__name__, max_output=kwargs.get('max_output')))
        result = original(*args, **kwargs)
        outputs.append(result.model_dump())
        return result
    media.gen.generate = generate
    try:
        with tempfile.TemporaryDirectory(prefix='direct-audio-') as temp, LessonExecutor() as queue:
            service = media.MediaLessons(queue, Lock(), lambda *args: (Path(temp), saved, 'profile'), lambda *args: None, RLock())
            for language, level in [('en','easy'),('te','intermediate'),('hi','expert')]:
                row = {}; report['languages'][language] = row
                before = time.perf_counter()
                try:
                    service.speech.verify(language)
                    row['voice_probe_seconds'] = round(time.perf_counter()-before,4)
                    row['voice'] = str(service.speech.path(language))
                    row['voice_probe'] = 'nonempty_valid_wav'
                    before = time.perf_counter(); initial_calls=len(calls)
                    state = service.prepare('profile','find',level,'audio',language=language)
                    first = None
                    while state['status'] not in ('ready','failed') and time.perf_counter()-before < 160:
                        time.sleep(.025)
                        state=service.get('profile','find',level,'audio',language=language)
                        if first is None and state.get('completed_sentences'): first=time.perf_counter()-before
                    row.update(status=state['status'], difficulty=level, first_playable_seconds=round(first,4) if first else None, total_seconds=round(time.perf_counter()-before,4), llm_calls=len(calls)-initial_calls, error=state.get('error'), timings=state.get('timings'), script=[s.get('spoken_text') for s in state.get('sentences',[])])
                    if state['status']=='ready':
                        row['audio_seconds']=state['duration']
                        row['segments']=[{k:s.get(k) for k in ('script_seconds','script_cache_hit','synthesis_seconds')} for s in state['sentences']]
                        reads=[]; cache_calls=len(calls)
                        for _ in range(20):
                            start=time.perf_counter(); service.get('profile','find',level,'audio',language=language); reads.append(1000*(time.perf_counter()-start))
                        row['cache_p95_ms']=round(sorted(reads)[18],3); row['cache_llm_calls']=len(calls)-cache_calls
                except Exception as e: row.update(status='failed', error=f'{type(e).__name__}: {e}')
                if row.get('status') != 'ready' and outputs: row['last_raw_model_output'] = outputs[-1]
                print(language, json.dumps(row,ensure_ascii=False),flush=True)
                (ROOT/'evaluation/multilingual_audio_latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        media.gen.generate=original; stop.set(); worker.join()
    report['memory']={k:round(v,1) for k,v in memory.items()}
    report['memory']['limitation']='Visible Ollama process RSS may exclude the model runner; system usage includes unrelated processes. RSS is not a complete deployment RAM measurement.'
    import httpx
    try:
        loaded = httpx.get('http://127.0.0.1:11434/api/ps',trust_env=False,timeout=5).json()
        report['memory']['ollama_api_loaded_models']=[{k:m.get(k) for k in ('name','size','size_vram','context_length')} for m in loaded.get('models',[])]
    except Exception as error: report['memory']['ollama_api_error']=type(error).__name__
    (ROOT/'evaluation/multilingual_audio_latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report['memory']),flush=True)

if __name__=='__main__': run()
