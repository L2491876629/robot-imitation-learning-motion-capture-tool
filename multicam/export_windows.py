import av
from qc_sync import root,rows,out,Counter,csv,Path,Fraction,ThreadPoolExecutor,sys
import hashlib,subprocess,shutil,os,uuid,time
base=root/'01_Aligned';base.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,L):
 p=base/name;tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,L[0]);w.writeheader();w.writerows(L)
 tmp.replace(p)
w=read(out/'windows.csv'); W={x['take']:x for x in w};assert len(W)==len(w)==197 and len(rows)==985
assert Counter(x['status'] for x in w)=={'candidate':161,'review':20,'weak':16}
assert {x['take_id'] for x in rows}==set(W)
assert all({x['camera_id'] for x in rows if x['take_id']==n}=={'01','02','03','04','05'} for n in W)
assert len({x['rel_path'] for x in rows})==985
save('未导出_无时间窗.csv',[r for r in rows if W[r['take_id']]['status']=='weak'])
log=base/'export.csv';prior={r['clip']:r for r in read(log)} if log.exists() else {};jobs=[]
for r in rows:
 t=r['take_id'];a=W[t];status=a['status'];src=root/r['rel_path'];assert src.stat().st_size==int(r['size_bytes'])
 if status=='weak':continue
 dst=base/('videos' if status=='candidate' else 'review/videos')/Path(*Path(r['rel_path']).parts[2:]);assert dst.resolve().is_relative_to(base.resolve())
 fps=Fraction(r['fps']);s=float(a['cam'+str(int(r['camera_id']))+'_start_s']);l=float(a['common_s']);k=round(s*fps);n=min(round(l*fps),int(r['nb_frames'])-k);assert k>=0 and n>0 and abs(n/float(fps)-l)<.018
 jobs.append((r,src,dst,fps,s,l,k,n,status))
assert len(set(j[2] for j in jobs))==len(jobs)==905
if '--pilot' in sys.argv:jobs=[j for j in jobs if j[0]['take_id']=='013']
def work(job):
 r,src,dst,fps,s,l,k,n,status=job;key=r['clip_id'];start=k/float(fps);dur=n/float(fps)
 try:
  assert sha(src)==r['sha256'],'source changed'
  dst.parent.mkdir(parents=True,exist_ok=True)
  rec=dict(clip=key,status=status,source_hash=r['sha256'],path=dst.relative_to(root).as_posix(),requested_s=s,start_frame=k,start_s=round(start,8),round_ms=round((start-s)*1000,4),window_s=l,frames=n,fps=str(fps))
  if dst.exists():
   b=prior[key];assert all(str(v)==b[z] for z,v in rec.items()) and sha(dst)==b['output_hash'];return b
  temp=dst.with_name(uuid.uuid4().hex+'.part.mp4');assert shutil.disk_usage(root).free>5*2**30
  cmd=['ffmpeg','-v','error','-xerror','-nostdin','-n','-threads','3','-i',str(src),'-map','0:v:0','-map','0:a:0','-vf',f'trim=start_frame={k}:end_frame={k+n},setpts=PTS-STARTPTS','-af',f'atrim=start={start:.9f}:end={start+dur:.9f},asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0','-fps_mode','passthrough','-c:v','libx264','-threads','5','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(temp)]
  p=subprocess.run(cmd,capture_output=True);assert not p.returncode and not p.stderr,p.stderr[:250]
  with av.open(str(temp)) as c:
   v=c.streams.video[0];v.thread_count=3;a=c.streams.audio[0];assert (v.width,v.height,v.name,a.name,a.rate,a.channels)==(1920,1080,'h264','aac',48000,2)
   assert abs(float(v.average_rate)-float(fps))<.01 and abs(v.start_time*v.time_base)<.001
   nv=na=0
   for f in c.decode(video=0,audio=0):
    assert not f.is_corrupt
    if isinstance(f,av.VideoFrame):
     assert abs(f.time-nv/float(fps))<.001;nv+=1
    else:na+=f.samples
   assert nv==n and na>0,(nv,n,na)
   rec.update(audio_delta_ms=round(1000*(float(a.duration*a.time_base)-dur),2),output_hash=sha(temp),bytes=temp.stat().st_size)
  temp.rename(dst);return rec
 except Exception as e:return dict(clip=key,error=repr(e)[:320])
ok=[];bad=[];tm=time.monotonic()
with ThreadPoolExecutor(5) as pool:
 for i in range(0,len(jobs),5):
  for rec in pool.map(work,jobs[i:i+5]):
   if 'error' in rec:bad.append(rec);print(rec,flush=True)
   else:ok.append(rec);prior[rec['clip']]=rec
  if prior:save('export.csv',list(prior.values()))
  if bad:save('failed.csv',bad)
  if i%50==0:print(i+5,len(bad),round(time.monotonic()-tm,1),flush=True)
  if len(bad)>=5:break
print('verified',len(ok),Counter(x['status'] for x in ok),'errors',len(bad),flush=True);assert not bad
if '--pilot' not in sys.argv:
 L=read(log);assert len(L)==905 and {r['clip'] for r in L}=={j[0]['clip_id'] for j in jobs};assert {root/r['path'] for r in L}==set(base.rglob('*.mp4'));print('FINAL',sum(int(r['bytes']) for r in L)/2**30, max(abs(float(r['audio_delta_ms'])) for r in L),flush=True)