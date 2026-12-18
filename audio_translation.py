"""Local, lazy CPU translation for cached audio lessons. No network at runtime."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

REPOSITORY = 'ai4bharat/indictrans2-en-indic-dist-200M'
REVISION = '2cfd0a20057756d756bf3e53528f492afc52f91a'
LANGUAGES = {'hi': 'hin_Deva', 'te': 'tel_Telu'}
PREPROCESSING_REVISION = 1
NUMBER_PATTERN = r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?'
ARITHMETIC_PATTERN = NUMBER_PATTERN+r'(?:\s*[-+*/=^]\s*'+NUMBER_PATTERN+r')+'


class TranslationError(ValueError):
    pass


def configuration():
    path = Path(os.getenv('AUDIO_TRANSLATOR_MODEL_DIR', str(Path('data/translation_pilot') / REVISION))).resolve()
    beams = int(os.getenv('AUDIO_TRANSLATOR_BEAMS', '1'))
    threads = int(os.getenv('AUDIO_TRANSLATOR_THREADS', '2'))
    if beams not in (1, 5) or not 1 <= threads <= 4:
        raise TranslationError('Use 1 or 5 translator beams and 1–4 CPU threads.')
    return dict(repository=REPOSITORY, revision=REVISION, directory=str(path), beams=beams, threads=threads,
                preprocessing_revision=PREPROCESSING_REVISION,
                timeout_seconds=max(1, min(120, int(os.getenv('AUDIO_TRANSLATOR_TIMEOUT_SECONDS', '30')))))


def protected_spans(text, terms):
    spans=[]
    # Balanced complexity expressions retain nested parentheses, e.g. O(alpha(n)).
    for start in re.finditer(r'\b[OΘΩ]\(', text):
        depth=1;end=start.end()
        while end < len(text) and depth:
            depth += (text[end]=='(') - (text[end]==')');end+=1
        if depth == 0: spans.append((start.start(),end))
    # Keep arithmetic together instead of asking the model to carry a separate
    # placeholder for every number/operator in a worked calculation.
    pattern=ARITHMETIC_PATTERN+r'|`[^`]+`|\$[^$]+\$|\b[A-Z][A-Z0-9]{1,}s?\b|\b[a-zA-Z]\s*[-+*/^]\s*\d+(?:\.\d+)?\b|'+NUMBER_PATTERN+r'(?:%|(?:st|nd|rd|th)\b)?'
    spans += [(m.start(),m.end()) for m in re.finditer(pattern,text)]
    for term in sorted(set(terms),key=len,reverse=True):
        value=term.strip('`')
        if value: spans += [(m.start(),m.end()) for m in re.finditer(re.escape(value),text)]
    # Variables in a formula stay variables in surrounding prose too.
    variables=set()
    for left,right in spans:
        value=text[left:right]
        if re.match(r'[OΘΩ]\(|[a-zA-Z]\s*[-+*/^]',value):
            variables.update(re.findall(r'\b[a-z]\b',value))
    for variable in variables:
        spans += [(m.start(),m.end()) for m in re.finditer(r'\b'+variable+r'\b',text)]
    selected=[]
    for left,right in sorted(set(spans),key=lambda p:(p[0],-(p[1]-p[0]))):
        if not selected or left >= selected[-1][1]: selected.append((left,right))
    return selected


def protect(text, terms):
    spans=protected_spans(text,terms)
    prefix='ATX'+hashlib.sha256(text.encode()).hexdigest()[:8]
    while prefix in text: prefix+='X'
    pieces=[];mapping={};offset=0
    for index,(left,right) in enumerate(spans):
        marker=f'{prefix}#{index}'
        pieces += [text[offset:left],marker];mapping[marker]=text[left:right].strip('`');offset=right
    pieces.append(text[offset:])
    return ''.join(pieces),mapping


def restore(text, mapping):
    for marker,value in mapping.items():
        prefix,index=marker.split('#')
        pattern=r'\b'+re.escape(prefix)+r'\s*#\s*'+index+r'\b'
        matches=list(re.finditer(pattern,text))
        if len(matches)!=1:
            raise TranslationError('Translation did not preserve a protected term or formula. Your Text lesson is still available.')
        text=re.sub(pattern,lambda _:value,text)
    return text


def literal_only(text, terms):
    spans = protected_spans(text, terms)
    remaining = text
    for left, right in reversed(spans):
        remaining = remaining[:left] + remaining[right:]
    return bool(spans) and not any(c.isalpha() for c in remaining)


def split_source(text, terms):
    spans=protected_spans(text,terms)
    candidates=[m.end() for m in re.finditer(r'(?<=[,;.!?])\s+|\s+',text)
                if not any(left < m.start() < right for left,right in spans)]
    if not candidates:
        raise TranslationError('This source cannot fit the translation window without cutting a formula or term.')
    middle=min(candidates,key=lambda n:abs(n-len(text)/2))
    return text[:middle].strip(),text[middle:].strip()


class IndicTranslator:
    """One resident CPU model; caller serializes calls with the existing inference lock."""
    def __init__(self):
        self.model=None;self.tokenizer=None;self.config=None

    def load(self):
        config=configuration()
        if self.model is not None and config==self.config: return
        path=Path(config['directory'])
        try: manifest=json.loads((path/'pilot-manifest.json').read_text())
        except (OSError,ValueError) as exc:
            raise TranslationError('The offline translator is not installed. Run scripts/setup_audio_translator.py --download.') from exc
        if manifest.get('revision')!=REVISION or manifest.get('repository')!=REPOSITORY:
            raise TranslationError('The installed translator revision does not match the approved model.')
        # Verify downloaded model code and weights once before executing/loading them.
        for name,expected in manifest.get('sha256',{}).items():
            if Path(name).name!=name: raise TranslationError('Invalid translator manifest path.')
            try:
                with (path/name).open('rb') as file: actual=hashlib.file_digest(file,'sha256').hexdigest()
            except OSError as exc: raise TranslationError('The installed translator has missing files. Rerun its setup command.') from exc
            if actual!=expected: raise TranslationError('An installed translator file failed its checksum check. Rerun its setup command.')
        required = {'model.safetensors', 'modeling_indictrans.py', 'configuration_indictrans.py',
                    'tokenization_indictrans.py', 'config.json', 'generation_config.json',
                    'tokenizer_config.json', 'special_tokens_map.json', 'dict.SRC.json',
                    'dict.TGT.json', 'model.SRC', 'model.TGT'}
        if not required <= set(manifest.get('sha256',{})):
            raise TranslationError('The installed translator manifest is incomplete.')
        import psutil
        if psutil.virtual_memory().available < 1536*2**20:
            raise TranslationError('Insufficient free RAM to load the offline translator. Close other applications and retry; the PDF lesson is available.')
        os.environ.setdefault('HF_MODULES_CACHE',str(path.parent/'modules'))
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
            from IndicTransToolkit import IndicProcessor
        except ImportError as exc:
            raise TranslationError('Offline translator CPU dependencies are missing. See README: offline audio translation.') from exc
        torch.set_num_threads(config['threads'])
        try: torch.set_num_interop_threads(1)
        except RuntimeError: pass
        self.model=None;self.tokenizer=None
        self.tokenizer=AutoTokenizer.from_pretrained(str(path),trust_remote_code=True,local_files_only=True)
        self.model=AutoModelForSeq2SeqLM.from_pretrained(str(path),trust_remote_code=True,local_files_only=True,
            torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval()
        self.processor_type=IndicProcessor;self.torch=torch;self.config=config

    def translate(self,text,language,terms=()):
        if language not in LANGUAGES: raise TranslationError('The offline translator supports Hindi and Telugu audio.')
        if literal_only(text, terms): return text.strip('` ')
        self.load();deadline=time.monotonic()+self.config['timeout_seconds']
        def run(source,depth=0):
            if time.monotonic() >= deadline: raise TranslationError('Offline translation timed out. Your Text lesson is still available.')
            if literal_only(source, terms): return source.strip('` ')
            masked,mapping=protect(source,terms)
            processor=self.processor_type(inference=True)
            prepared=processor.preprocess_batch([masked],src_lang='eng_Latn',tgt_lang=LANGUAGES[language])
            encoded=self.tokenizer(prepared,padding='longest',truncation=False,return_tensors='pt')
            too_long=encoded['input_ids'].shape[1]>self.model.config.max_source_positions
            translated=None
            if not too_long:
                budget=self.model.config.max_target_positions-1
                with self.torch.inference_mode():
                    generated=self.model.generate(**encoded,use_cache=True,do_sample=False,num_beams=self.config['beams'],
                        min_length=0,max_new_tokens=budget,max_time=max(.1,deadline-time.monotonic()))
                too_long=generated.shape[1]>=budget+1 or generated[0,-1].item()!=self.model.config.eos_token_id
                if not too_long:
                    decoded=self.tokenizer.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=True)
                    try:
                        translated=restore(processor.postprocess_batch(decoded,lang=LANGUAGES[language])[0],mapping)
                    except TranslationError:
                        # Retry smaller original fragments under the same deadline;
                        # never save a translation with missing or invented anchors.
                        too_long=True
            if too_long:
                if depth>=6: raise TranslationError('Translation could not complete within the model window; no partial narration was saved.')
                left,right=split_source(source,terms)
                return run(left,depth+1)+' '+run(right,depth+1)
            if not translated or not translated.strip(): raise TranslationError('Offline translation returned no narration.')
            return translated.strip()
        return run(text)
