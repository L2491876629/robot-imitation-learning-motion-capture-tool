from locations import data_root
from pathlib import Path
import numpy as np,csv,itertools,sys,json
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
root=data_root()
out=root/'06_QualityControl/reports/1220_v1';out.mkdir(exist_ok=True)
rows=sorted(csv.DictReader((root/'00_Metadata/manifest.csv').open(encoding='utf-8-sig')),key=lambda r:r['clip_id'])
def save(name,L):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,L[0]);w.writeheader();w.writerows(L)
def inspect(r):
 import av
 p=root/r['rel_path'];assert p.stat().st_size==int(r['size_bytes'])
 with av.open(str(p)) as c:
  v=c.streams.video[0];v.thread_count=2;fps=float(Fraction(r['fps']));t=[];sharp=[];light=[];corrupt=0;audio=[];a0=None;gap=0;end=None
  for packet in c.demux(video=0,audio=0):
   for f in packet.decode():
    if isinstance(f,av.AudioFrame):
     assert f.sample_rate==48000
     if a0 is None:a0=f.time
     if end is not None:gap=max(gap,abs(f.time-end))
     end=f.time+f.samples/48000;audio.append(f.to_ndarray().mean(axis=0));continue
    i=len(t);t.append(f.time);corrupt+=int(f.is_corrupt)
    if i in (0,int(r['nb_frames'])//2,int(r['nb_frames'])-1):
     y=f.reformat(width=640,height=360,format='gray').to_ndarray().astype('f');light.append(round(float(y.mean()),1));sharp.append(round(float((4*y[1:-1,1:-1]-y[:-2,1:-1]-y[2:,1:-1]-y[1:-1,:-2]-y[1:-1,2:]).var()),1))
 x=np.concatenate(audio);d=np.diff(t)*fps
 q=dict(id=r['clip_id'],frames=len(t),count_diff=len(t)-int(r['nb_frames']),corrupt=corrupt,pts_irregular=int(((d<.5)|(d>1.5)).sum()),v0=t[0],v1=t[-1]+1/fps,a0=a0,a_gap_ms=round(gap*1000,2),luma=str(light),lap=str(sharp),rms_db=round(10*np.log10(float(np.mean(x*x))+1e-14),1))
 q['flag']=';'.join(k for k,b in [('decode',corrupt or q['count_diff']),('pts',q['pts_irregular']),('audio',gap>.003 or q['rms_db']<-65),('brightness',min(light)<30 or max(light)>225),('soft',min(sharp)<20)] if b)
 return q,x[:len(x)//4*4].reshape(-1,4).mean(1)
F=12000
def peak(a,b,limit):
 n=1<<(len(a)+len(b)-1).bit_length();z=np.fft.rfft(b,n)*np.fft.rfft(a,n).conj();z/=np.maximum(abs(z),np.median(abs(z))*.3+1e-9);z[:n//30]=0;z[int(n*.415):]=0
 y=abs(np.fft.irfft(z,n));lo=min(limit,len(a)*2//3);hi=min(limit,len(b)*2//3);y=np.r_[y[-lo:],y[:hi+1]];k=int(y.argmax());p=y[k];sn=p/(np.sqrt(np.mean(y*y))+1e-10);y[max(0,k-240):k+241]=0
 return k-lo,float(sn),float(p/(max(y.max(),1e-10)))
def pair(a,b):
 lag,s,u=peak(a,b,3*F);i=max(0,-lag);j=max(0,lag);m=min(len(a)-i,len(b)-j);votes=0
 for l,h in [(0,m//2),(m//2,m)]:
  k,v,_=peak(a[i+l:i+h],b[j+l:j+h],int(.25*F));votes+=int(abs(k)<=.015*F and v>=6)
 return lag,s,u,votes
def main():
 Q=[];P=[];assert len(rows)==985
 if '--resume' in sys.argv:
  Q=list(csv.DictReader((out/'clips.csv').open(encoding='utf-8-sig')));P=list(csv.DictReader((out/'pairs.csv').open(encoding='utf-8-sig')))
  assert len(P)==2*len(Q) and [q['id'] for q in Q]==[r['clip_id'] for r in rows[:len(Q)]]
  for p in P:p.update(halves=int(p['halves']),peak_rms=float(p['peak_rms']))
 with ThreadPoolExecutor(5) as pool:
  for name,g in itertools.groupby(rows[len(Q):],lambda r:r['take_id']):
   G=list(g);assert [r['camera_id'] for r in G]==['01','02','03','04','05'];q,x=zip(*pool.map(inspect,G));Q.extend(q)
   for i,j in itertools.combinations(range(5),2):
    k,s,u,v=pair(x[i],x[j]);P.append(dict(take=name,i=i+1,j=j+1,lag_ms=round(1000*(k/F+q[j]['a0']-q[i]['a0']),3),peak_rms=round(s,2),ratio=round(u,2),halves=v))
   if len(Q)%100==0:print(len(Q),flush=True);save('clips.csv',Q);save('pairs.csv',P)
 save('clips.csv',Q);save('pairs.csv',P);print(len(Q),Counter(q['flag'] for q in Q),Counter(p['halves'] for p in P),np.percentile([p['peak_rms'] for p in P],[10,25,50,75,90]))
if __name__=='__main__':main()