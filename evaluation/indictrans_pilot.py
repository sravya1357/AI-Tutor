"""Isolated CPU pilot of the approved model; never changes app defaults.

Run using evaluation/work/indictrans-venv/bin/python. No network inference or
implicit downloads. Input is the cached-topic audit, not regenerated PDF lessons.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_MODULES_CACHE']=str(ROOT/'data/translation_pilot/modules')
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,json,time,sys
from threading import Event,Thread
import psutil

REVISION='2cfd0a20057756d756bf3e53528f492afc52f91a'
MODEL=ROOT/'data/translation_pilot'/REVISION
OUT=ROOT/'evaluation/indictrans_pilot_latest.json'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=int,default=1);args=parser.parse_args()
    report=dict(model='ai4bharat/indictrans2-en-indic-dist-200M',revision=REVISION,device='cpu',dtype='float32',threads=2,cases=[],human_listening_review=False)
    mem={};stop=Event()
    def sample():
        while not stop.is_set():
            mem['peak_rss_mib']=max(mem.get('peak_rss_mib',0),psutil.Process().memory_info().rss/2**20)
            mem['system_peak_used_mib']=max(mem.get('system_peak_used_mib',0),psutil.virtual_memory().used/2**20)
            mem['minimum_available_mib']=min(mem.get('minimum_available_mib',float('inf')),psutil.virtual_memory().available/2**20)
            stop.wait(.05)
    worker=Thread(target=sample,daemon=True);worker.start()
    started=time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
        from IndicTransToolkit import IndicProcessor
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        tokenizer=AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
        model=AutoModelForSeq2SeqLM.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval()
        report['cold_load_seconds']=round(time.perf_counter()-started,4)
        source=json.loads((ROOT/'evaluation/audio_audit/results.json').read_text())['inputs']
        for beam in (1,5):
            for item in source:
                for language,target in [('hi','hin_Deva'),('te','tel_Telu')]:
                    for run in range(args.runs):
                        start=time.perf_counter();ip=IndicProcessor(inference=True)
                        batch=ip.preprocess_batch([item['text']],src_lang='eng_Latn',tgt_lang=target)
                        encoded=tokenizer(batch,padding='longest',truncation=False,return_tensors='pt')
                        if encoded['input_ids'].shape[1]>256:raise ValueError('Source exceeds the model input window; never truncate it.')
                        with torch.inference_mode():
                            output=model.generate(**encoded,use_cache=True,min_length=0,max_new_tokens=255,num_beams=beam,num_return_sequences=1,do_sample=False)
                        with tokenizer.as_target_tokenizer():
                            decoded=tokenizer.batch_decode(output,skip_special_tokens=True,clean_up_tokenization_spaces=True)
                        translated=ip.postprocess_batch(decoded,lang=target)[0]
                        row=dict(topic=item['topic'],language=language,beams=beam,run=run,seconds=round(time.perf_counter()-start,4),input_tokens=int(encoded['input_ids'].shape[1]),output_tokens=int(output.shape[1]),source=item['text'],text=translated,ended=bool(output[0,-1].item()==model.config.eos_token_id),reached_limit=output.shape[1]>=256)
                        report['cases'].append(row)
                        report['memory']={k:round(v,1) for k,v in mem.items()}
                        OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                        print(json.dumps(row,ensure_ascii=False),flush=True)
        report['status']='completed'
    except Exception as e:
        report.update(status='failed',error_type=type(e).__name__,error=str(e));raise
    finally:
        stop.set();worker.join();report['memory']={k:round(v,1) for k,v in mem.items()};OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
