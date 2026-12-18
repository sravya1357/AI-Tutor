"""Real protected translation, Piper and full-module cache checks; temp artifacts only."""
import os,sys,json,time,tempfile
from pathlib import Path
from threading import Lock,RLock,Event,Thread
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
os.environ['AUDIO_TRANSLATION_BACKEND']='indictrans'
os.environ['HF_HUB_OFFLINE']='1'
import psutil
import media_learning as media
from audio_translation import IndicTranslator
from lesson_queue import LessonExecutor


def main():
    inputs=json.loads((ROOT/'evaluation/audio_audit/results.json').read_text())['inputs']
    report=dict(methodology='Real CPU translator with protected technical terms/formulas, real installed Piper. Three repeats per topic/language for warm timings. Cached cabinet-secretary module is processed completely in both languages inside temporary storage. No Qwen calls are permitted. Source fidelity is qualitatively inspected separately; no human pronunciation/MOS claim.',cases=[],modules=[],qwen_calls=0)
    stop=Event();memory={}
    def sample():
        while not stop.is_set():
            memory['peak_rss_mib']=max(memory.get('peak_rss_mib',0),psutil.Process().memory_info().rss/2**20)
            memory['minimum_available_mib']=min(memory.get('minimum_available_mib',float('inf')),psutil.virtual_memory().available/2**20)
            memory['system_peak_used_mib']=max(memory.get('system_peak_used_mib',0),psutil.virtual_memory().used/2**20)
            stop.wait(.05)
    watcher=Thread(target=sample,daemon=True);watcher.start()
    translator=IndicTranslator();speech=media.PiperSpeech()
    def no_qwen(*args,**kwargs):
        report['qwen_calls']+=1;raise AssertionError('Native audio must not call Qwen')
    media.gen.generate=no_qwen
    def save():
        report['memory']={k:round(v,1) for k,v in memory.items()}
        (ROOT/'evaluation/indictrans_integration_latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    try:
        start=time.perf_counter();translator.load();report['cold_load_seconds']=round(time.perf_counter()-start,4)
        with tempfile.TemporaryDirectory(prefix='indic-audio-integration-') as temp:
            temp=Path(temp)
            for item in inputs:
                for language in ('hi','te'):
                    for run in range(3):
                        start=time.perf_counter()
                        text=translator.translate(item['text'],language,media.script_terms(item['text']))
                        media.validate_script(media.TeachingScript(segments=[dict(id='0',text=text)],chunk_ids=['0']),[dict(id='0',text=item['text'])],language)
                        report['cases'].append(dict(topic=item['topic'],language=language,run=run,translation_seconds=round(time.perf_counter()-start,4),source=item['text'],text=text))
                    speech.verify(language)
                    start=time.perf_counter();file=temp/f'{item["topic"]}-{language}.wav'
                    speech.synthesize(text,language,file)
                    report['cases'][-1].update(synthesis_seconds=round(time.perf_counter()-start,4),audio_seconds=media.wav_duration(file))
                    save();print('TOPIC',item['topic'],language,report['cases'][-1]['translation_seconds'],flush=True)
            basic=inputs[0]
            saved=media.read(ROOT/basic['cache_file'])
            docroot=temp/'module';docroot.mkdir()
            with LessonExecutor() as queue:
                service=media.MediaLessons(queue,Lock(),lambda *args:(docroot,saved,'profile'),lambda *args:None,RLock())
                service.translator=translator
                for language in ('hi','te'):
                    start=time.perf_counter();state=service.prepare('profile','cabinet','easy','audio',language=language)
                    first=None
                    while state['status'] not in ('ready','failed') and time.perf_counter()-start<180:
                        time.sleep(.02);state=service.get('profile','cabinet','easy','audio',language=language)
                        if first is None and state.get('completed_sentences'):first=time.perf_counter()-start
                    row=dict(language=language,status=state['status'],first_playable_seconds=round(first,4) if first is not None else None,total_seconds=round(time.perf_counter()-start,4),source_sentences=len(state.get('sentences',[])),prepared_sentences=state.get('completed_sentences'),audio_seconds=state.get('duration'),error=state.get('error'),narration=[s.get('spoken_text') for s in state.get('sentences',[])])
                    values=[]
                    if state['status']=='ready':
                        for _ in range(20):
                            tick=time.perf_counter();service.get('profile','cabinet','easy','audio',language=language);values.append(1000*(time.perf_counter()-tick))
                        row['cache_p95_backend_ms']=round(sorted(values)[18],3)
                    report['modules'].append(row);save();print('MODULE',json.dumps(row,ensure_ascii=False),flush=True)
    finally:
        stop.set();watcher.join();save()

if __name__=='__main__':main()
