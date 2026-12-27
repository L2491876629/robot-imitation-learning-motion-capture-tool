import av
from qc_sync import *
import subprocess

def read(n):return list(csv.DictReader((out/n).open(encoding='utf-8-sig')))
def clock(r):
 with av.open(str(root/r['rel_path'])) as c:
  n=0;d=[]
  for f in c.decode(audio=0):
   d.append((f.time-n/48000)*1000);n+=f.samples
  return float(np.median(d)),float(np.ptp(d))
def solve(Q,P,G):
 with ThreadPoolExecutor(5) as e:clk,spread=map(np.array,zip(*e.map(clock,G)))
 A=[];b=[];w=[]
 for p in P:
  i,j=int(p['i'])-1,int(p['j'])-1
  A.append((np.eye(5)[j]-np.eye(5)[i])[1:]);b.append(float(p['lag_ms'])+clk[j]-clk[i]-1000*(float(Q[j]['a0'])-float(Q[i]['a0'])))
  w.append(min(3,float(p['peak_rms'])/10)*min(1,float(p['ratio'])/1.4)*int(p['halves']) if float(p['peak_rms'])>=7 else 0)
 A,b,w=map(np.array,(A,b,w));best=-1;d=None
 for ix in itertools.combinations(np.where(w>0)[0],4):
  a=A[list(ix)]
  if abs(np.linalg.det(a))<.5:continue
  x=np.linalg.solve(a,b[list(ix)]);score=w@np.maximum(0,1-((A@x-b)/25)**2)
  if score>best:best=score;d=x
 if d is None:return None,'weak',0,None
 for _ in range(3):
  ok=(abs(A@d-b)<25)&(w>0);W=np.sqrt(w*ok);d=np.linalg.lstsq(A*W[:,None],b*W,rcond=None)[0]
 ok=(abs(A@d-b)<25)&(w>0);deg=np.sum(abs(np.c_[-A.sum(1),A][ok]),axis=0)
 status='candidate' if min(deg)>=2 and sum(ok)>=7 and max(spread)<35 else 'review'
 return np.r_[0,d]/1000,status,int(sum(ok)),round(float(np.max(abs(A@d-b)[ok])),2)
def preview(name,G,start,length):
 import av
 target=root/'06_QualityControl/previews'/('sync_'+name+'.mp4');cmd=['ffmpeg','-v','error','-n'];f=[]
 for i,r in enumerate(G):
  cmd+=['-threads','2','-i',str(root/r['rel_path'])];f.append(f'[{i}:v]trim=start={start[i]:.6f},setpts=PTS-STARTPTS,fps=30,scale=480:270[v{i}]')
 f.append('[v0][v1][v2][v3][v4]xstack=inputs=5:layout=0_0|480_0|960_0|0_270|480_270:fill=black:shortest=1[o]')
 if not target.exists():subprocess.run(cmd+['-filter_complex',';'.join(f),'-map','[o]','-an','-t',str(length),'-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p',str(target)],check=True)
 with av.open(str(target)) as c:
  n=sum(1 for _ in c.decode(video=0));assert abs(n/30-length)<.12;print(target,n)
def main():
 Q=read('clips.csv');P=read('pairs.csv');test='--test' in sys.argv;results=[]
 if not test:assert len(Q)==985 and len(P)==1970
 for i in range(0,len(Q),5):
  G=rows[i:i+5];name=G[0]['take_id'];q=Q[i:i+5];p=P[2*i:2*i+10]
  if test and name not in ['001','008','013','015']:continue
  assert [x['id'] for x in q]==[r['clip_id'] for r in G] and all(a['take']==name for a in p)
  d,status,k,err=solve(q,p,G);length=None;starts=[None]*5
  if d is not None:
   starts=max(np.array([float(x['v0']) for x in q])-d)+d;length=float(min(np.array([float(x['v1']) for x in q])-starts))
   if length<1 or any(x['flag'].replace('audio','') for x in q):status='review'
   if name=='013' and length>1:preview(name,G,starts,length)
  rec=dict(take=name,status=status,pairs=k,fit_max_ms=err,common_s=round(length,5) if length is not None else '',**{f'cam{j+1}_start_s':round(float(v),6) if v is not None else '' for j,v in enumerate(starts)})
  results.append(rec)
  if test:print(rec)
 save('pilot.csv' if test else 'windows.csv',results);print(Counter(x['status'] for x in results))
if __name__=='__main__':main()