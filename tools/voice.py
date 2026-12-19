import os,json,subprocess,base64
import numpy as np, soundfile as sf,onnxruntime as ort
from kokoro_onnx import Kokoro
from misaki import ja
j=ja.JAG2P()
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
session=ort.InferenceSession('kokoro-v1.0.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
k=Kokoro.from_session(session,'voices-v1.0.bin')
import sys,tempfile,datetime
from pathlib import Path
date=datetime.date.fromisoformat(sys.argv[1]).isoformat()
folder=Path('daily').resolve()
lesson=folder/(date+'.json')
data=json.loads(lesson.read_text())
assert len(data['en'])==len(data['ja'])==20
T=[x for a,b in zip(data['en'],data['ja']) for x in (a[0],a[2],b[0],b[3])]
cache=tempfile.TemporaryDirectory()
os.chdir(cache.name)
for i,t in enumerate(T):
 jp=i%4>=2
 if i%10==0:pack=[]
 if not os.path.exists(f'{i}.mp3'):
  p=j(t)[0] if jp else k.tokenizer.phonemize(t,'en-us')
  p=p.replace('toːʥoːkoː','toːʥoːɡɯʨi').replace('toːʥoːkɯʨi','toːʥoːɡɯʨi')
  print(i,p,flush=True)
  x,sr=k.create(p,voice='jm_kumo' if jp else 'am_michael',speed=.96 if i%2==0 else 1,is_phonemes=True)
  sf.write('clip.wav',np.pad(x,(1800,3900)),sr)
  subprocess.run(['ffmpeg','-loglevel','error','-i','clip.wav','-af','loudnorm=I=-17:TP=-2:LRA=9','-ar','24000','-b:a','56k',f'{i}.mp3'],check=True)
 pack.append(base64.b64encode(open(f'{i}.mp3','rb').read()).decode())
 if i%10==9:json.dump(pack,open(folder/f'{date}-{i//10}.json','w'))

data['audio']=True
lesson.write_text(json.dumps(data,ensure_ascii=False,indent=1))
