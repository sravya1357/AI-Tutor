// Real offline translation/Piper; only canonical English lesson preparation is a fixture.
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import { mkdtemp,rm,writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join,resolve } from 'node:path';
import { createServer } from 'vite';
import assert from 'node:assert/strict';
const root=await mkdtemp(join(tmpdir(),'tutor-translation-'));
const python=process.env.TUTOR_PYTHON||'.venv/bin/python';
const backend=spawn(python,['-c',`
import sys,json,uvicorn
from pathlib import Path
import pymupdf
import main,media_learning
from test_app import LocalTestEncoder
main.ROOT=Path(sys.argv[1]);main.rag.encoder=LocalTestEncoder
saved=json.loads(Path('data/4d6d24ad-7767-456d-9240-904e8c0a0b18/lessons/b5f2031eb62e37c6d38287b38f83afeaed2665f0424eb3c29c1a38a596a13d57-easy-concise.json').read_text())
part=saved['parts'][0]
with pymupdf.open() as doc:
 page=doc.new_page();page.insert_text((40,45),'Cabinet secretary',fontsize=18)
 body=part['focus_text']+' '+part['explanation']+' '+ ' '.join(x['text'] for x in part.get('supplements',[]))
 page.insert_textbox(pymupdf.Rect(40,75,550,780),body,fontsize=11)
 (main.ROOT/'demo.pdf').write_bytes(doc.tobytes())
qwen_native=0
original=main.gen.generate
def fixture(schema,task,chunks,**options):
 global qwen_native
 if schema is media_learning.TeachingScript:
  qwen_native+=1;raise RuntimeError('Native translation attempted a Qwen call')
 if issubclass(schema,main.gen.LessonPart):
  return schema(explanation=part['explanation'],key_idea=part['focus_text'],chunk_ids=[chunks[0]['id']],supplements=part.get('supplements',[]))
 raise RuntimeError('Unexpected inference in translation smoke')
main.gen.generate=fixture
native_script=media_learning.teaching_script
def english_fixture(batch,language,level,title):
 if language=='en':return media_learning.TeachingScript(segments=[dict(id=s['id'],text=s['text']) for s in batch],chunk_ids=[s['id'] for s in batch])
 return native_script(batch,language,level,title)
media_learning.teaching_script=english_fixture
@main.app.get('/__translation/metrics')
def metrics():return dict(qwen_native_calls=qwen_native)
uvicorn.run(main.app,host='127.0.0.1',port=8031,log_level='warning')
`,root],{stdio:'inherit',env:{...process.env,HF_HUB_OFFLINE:'1',AUDIO_TRANSLATION_BACKEND:'indictrans',AUDIO_TRANSLATOR_MODEL_DIR:resolve('data/translation_pilot/2cfd0a20057756d756bf3e53528f492afc52f91a'),HF_MODULES_CACHE:resolve('data/translation_pilot/modules'),PIPER_VOICE_DIR:resolve('data/voices')}});
let vite,browser;
try{
 for(let n=0;n<80;n++){
  if(backend.exitCode!==null)throw Error('Translation fixture backend exited');
  if(await fetch('http://127.0.0.1:8031/docs').catch(()=>false))break;
  await new Promise(r=>setTimeout(r,250));
 }
 vite=await createServer({server:{host:'127.0.0.1',port:5197,proxy:{'/api':'http://127.0.0.1:8031'}}});await vite.listen();
 browser=await chromium.launch({headless:true});const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:5197');await page.locator('input[type=file]').setInputFiles(join(root,'demo.pdf'));
 await page.getByText('ready',{exact:true}).waitFor();await page.getByText('Open',{exact:true}).click();await page.locator('.module-card').first().click();
 await page.getByRole('button',{name:'Audio',exact:true}).click();
 const report={methodology:'Real browser, CPU IndicTrans2 and installed Piper; isolated text-based PDF with the cached cabinet-secretary English lesson as a deterministic Text-generation fixture. First Hindi request includes cold translator loading; Telugu reuses the loaded model. Times are click/select to audible playback and ready download, not whole-PDF promises.',languages:{}};
 for(const language of ['hi','te','hi']){
  const key=report.languages[language]?language+'-cached':language;const start=performance.now();
  await page.getByLabel('Audio language',{exact:true}).selectOption(language);
  await page.waitForFunction(()=>document.querySelector('.audio-lesson audio[controls]')?.currentTime>.1,{},{timeout:60000});
  const first=performance.now()-start;
  assert.equal(await page.locator('.audio-transcript-panel').getAttribute('open'),null);
  await page.locator('.audio-transcript-panel summary').click();
  const text=await page.locator('.audio-transcript').textContent();
  assert.ok((language==='hi'?/[\u0900-\u097f]/:/[\u0c00-\u0c7f]/).test(text));assert.ok(!/ATX[a-f0-9]+\s*#/.test(text));
  await page.getByText('Download WAV',{exact:true}).waitFor({timeout:120000});
  report.languages[key]={first_playback_ms:Math.round(first),complete_ms:Math.round(performance.now()-start),segments:await page.locator('.audio-transcript [role=button]').count()};
  const url=new URL(await page.getByText('Download WAV',{exact:true}).getAttribute('href'),page.url()).href;
  const wav=await page.request.get(url);assert.equal((await wav.body()).subarray(0,4).toString(),'RIFF');
 }
 assert.deepEqual(errors,[]);report.metrics=await(await page.request.get('http://127.0.0.1:8031/__translation/metrics')).json();assert.equal(report.metrics.qwen_native_calls,0);
 await writeFile('evaluation/translation_browser_latest.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
}finally{if(browser)await browser.close();if(vite)await vite.close();backend.kill('SIGTERM');await new Promise(r=>backend.once('exit',r));await rm(root,{recursive:true,force:true});}
