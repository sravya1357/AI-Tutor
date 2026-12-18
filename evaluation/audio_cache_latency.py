"""Real Ollama/Piper cache check in temporary storage; no PDF library changes."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from threading import Lock,RLock
from dotenv import load_dotenv

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));load_dotenv(ROOT/'.env')
import media_learning as media
from lesson_queue import LessonExecutor


def main():
    source=next(p for p in (ROOT/'data/history').glob('*/lessons/*-easy-concise.json') if media.read(p).get('title')=='Union and Find Algorithms')
    saved=media.read(source)
    text=next(media.lesson_sections(saved))[1]
    short=dict(saved,parts=[dict(heading=saved['title'],explanation=text,sources=[],supplements=[])],status='ready')
    report=dict(methodology='Real Qwen3 English script from an existing cached Union/Find lesson excerpt, real Piper; temporary artifacts only. Second run changes the actual voice to the installed English libritts model. Twenty backend cache reads; missing-file repair from shared WAV. This is not Hindi/Telugu translator or full-module performance.',source_file=str(source.relative_to(ROOT)))
    model_calls=[];tts_calls=[]
    original=media.gen.generate;original_speech=media.PiperSpeech.synthesize
    def generate(*args,**kwargs):
        model_calls.append(args[0].__name__);return original(*args,**kwargs)
    def speech(self,text,language,target):
        tts_calls.append(dict(probe=target.name=='probe.wav',voice=str(self.path(language))))
        return original_speech(self,text,language,target)
    media.gen.generate=generate;media.PiperSpeech.synthesize=speech
    def finish(service):
        started=time.perf_counter()
        state=service.prepare('profile','module','easy','audio')
        while state['status'] not in ('ready','failed') and time.perf_counter()-started<180:
            time.sleep(.01);state=service.get('profile','module','easy','audio')
        if state['status']!='ready':raise RuntimeError(state.get('error','Audio did not complete'))
        return state,time.perf_counter()-started
    try:
        with tempfile.TemporaryDirectory(prefix='tutor-script-cache-') as temp,LessonExecutor() as queue:
            service=media.MediaLessons(queue,Lock(),lambda *args:(Path(temp),short,'profile'),lambda *args:None,RLock())
            first,elapsed=finish(service)
            report['initial']=dict(seconds=round(elapsed,4),qwen_calls=len(model_calls),tts_calls=len(tts_calls),sentences=len(first['sentences']))
            before=len(model_calls);before_tts=len(tts_calls)
            os.environ['PIPER_VOICE_EN']='en_US-libritts_r-medium'
            second,elapsed=finish(service)
            report['changed_voice']=dict(seconds=round(elapsed,4),qwen_calls=len(model_calls)-before,tts_calls=len(tts_calls)-before_tts,all_script_cache_hits=all(s['script_cache_hit'] for s in second['sentences']))
            values=[]
            for _ in range(20):
                started=time.perf_counter();state=service.get('profile','module','easy','audio');values.append(1000*(time.perf_counter()-started))
            report['prepared_cache']=dict(reads=20,p95_backend_ms=round(sorted(values)[18],3))
            directory=Path(temp)/'media'/second['id']
            (directory/'0.wav').unlink()
            before=len(model_calls);before_tts=len(tts_calls)
            repaired,elapsed=finish(service)
            report['missing_clip_repair']=dict(seconds=round(elapsed,4),qwen_calls=len(model_calls)-before,tts_calls=len(tts_calls)-before_tts,audio_cache_hit=repaired['sentences'][0]['audio_cache_hit'])
    finally:
        media.gen.generate=original;media.PiperSpeech.synthesize=original_speech
    (ROOT/'evaluation/audio_cache_latency_latest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
