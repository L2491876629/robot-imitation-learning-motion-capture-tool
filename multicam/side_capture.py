from locations import data_root
"""Side-block v1. Run from motion-reference venv, no training imports."""
from pathlib import Path
import numpy as np, cv2 as cv, csv,sys,os,subprocess,hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
cv.setNumThreads(1)
R=data_root();TAG='side_066_106_v1';H=R/'02_HumanMotion'/TAG;B=R/'03_TaskAnnotations'/TAG;Q=R/'06_QualityControl/reports'/TAG;V=R/'06_QualityControl/previews'/TAG
MODEL=Path.home()/'robot_motion_reference/models/pose_landmarker_lite.task'
CAMS=('02','04','05');TAKES=[f'{i:03}' for i in range(66,107)]
def table(p):return list(csv.DictReader((R/p).open(encoding='utf-8-sig')))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,**d):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.partial.npz');np.savez_compressed(tmp,**d);tmp.replace(p)
def tab(p,L):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.part');
 with tmp.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,L[0]);w.writeheader();w.writerows(L)
 tmp.replace(p)
W={a['take']:a for a in table('06_QualityControl/reports/1220_v1/windows.csv') if a['take'] in TAKES}
M={(a['take_id'],a['camera_id']):a for a in table('00_Metadata/manifest.csv') if a['category_dir']=='侧移脚挡球' and a['camera_id'] in CAMS}
assert set(W)==set(TAKES) and set(M)=={(n,c) for n in TAKES for c in CAMS}
assert len([r for r in table('00_Metadata/manifest.csv') if r['category_dir']=='侧移脚挡球' and r['camera_id'] in CAMS])==len(M)
assert len([r for r in table('06_QualityControl/reports/1220_v1/windows.csv') if r['take'] in TAKES])==len(W)
def path(n,c):
 r=M[n,c];p=R/r['rel_path'];assert not Path(r['rel_path']).is_absolute() and '..' not in p.parts and p.is_relative_to(R/'01_Raw');assert p.parts[-3]=='侧移脚挡球' and p.parent.name.startswith(n+'_') and p.name==c+'.mp4';return p
def readpts(p):
 a=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]));return np.array([float(f['best_effort_timestamp_time']) for f in a['frames']])
def components(bgr,gray,bg,c):
 # Half-size frame. Candidate list, not labels. White moving blobs with size, shape and contrast tests.
 h,w=gray.shape;y0,lo,hi={'02':(285,18,77),'04':(244,6,46),'05':(260,12,94)}[c];diff=cv.subtract(gray,bg)
 mask=((gray>142)&(diff>21)&(bgr.max(2).astype('i')-bgr.min(2)<72)).astype('uint8');mask[:y0]=0
 mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8));items=[]
 for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
  x,y,u,v=cv.boundingRect(cnt);s=max(u,v);a=cv.contourArea(cnt)
  if s<lo or s>hi or min(u,v)<.43*s or a<.23*u*v:continue
  circ=4*np.pi*a/(cv.arcLength(cnt,True)**2+1e-6);score=.45*circ+.35*min(u,v)/s+.2*min(1,float(diff[y:y+v,x:x+u].mean())/55)
  items.append([2*x+u,2*y+v,s,score])
 out=np.full((6,4),np.nan,'f');items=sorted(items,key=lambda a:-a[3])[:6]
 if items:out[:len(items)]=items
 return out
def capture(key):
 import mediapipe as mp
 from mediapipe.tasks.python import vision,BaseOptions
 n,c=key;p=path(n,c);r=M[key];sha=digest(p);assert sha==r['sha256'];modelsha=digest(MODEL);ver=digest(Path(__file__))
 offset=float(W[n][f'cam{int(c)}_start_s']);target=H/'pose2d'/n/(c+'.npz');ball=B/'candidates'/n/(c+'.npz')
 if target.exists() and ball.exists():
  for file in (target,ball):
   with np.load(file) as f:assert str(f['sha'])==sha and str(f['model'])==modelsha and str(f['version']) in (ver,'df75e1ca202a193177a560bb5001a143af62a262d71b0678ecaf655272c73d99') and float(f['offset'])==offset and len(f['pts'])==int(r['nb_frames'])
  return n,c,'verified cache'
 pts=readpts(p);N=len(pts);assert N==int(r['nb_frames']) and np.all(np.diff(pts)>0)
 cap=cv.VideoCapture(str(p));samples=[]
 for i in np.linspace(0,N-1,13).astype(int):
  cap.set(cv.CAP_PROP_POS_FRAMES,int(i));ok,im=cap.read();assert ok;samples.append(cv.cvtColor(cv.resize(im,(960,540)),cv.COLOR_BGR2GRAY))
 cap.release();bg=np.median(samples,axis=0).astype('uint8');cap=cv.VideoCapture(str(p));pose=np.full((N,33,4),np.nan,'f');relative=pose[:,:,:3].copy();proposals=np.full((N,6,4),np.nan,'f');x,y,u,h={'02':(512,0,1408,1080),'04':(496,132,920,920),'05':(336,0,1248,1080)}[c];scale=.5 if c!='04' else .75
 opt=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.4,min_pose_presence_confidence=.4)
 with vision.PoseLandmarker.create_from_options(opt) as model:
  for i,t in enumerate(pts):
   ok,im=cap.read();assert ok and im.shape[:2]==(1080,1920)
   a=cv.resize(im[y:y+h,x:x+u],None,fx=scale,fy=scale);a=cv.cvtColor(a,cv.COLOR_BGR2RGB);o=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=a),round(t*1000))
   if o.pose_landmarks:
    pose[i]=[[k.x*u+x,k.y*h+y,k.visibility,k.presence] for k in o.pose_landmarks[0]];relative[i]=[[k.x,k.y,k.z] for k in o.pose_world_landmarks[0]]
   small=cv.resize(im,(960,540));proposals[i]=components(small,cv.cvtColor(small,cv.COLOR_BGR2GRAY),bg,c)
 cap.release();common=dict(pts=pts,time=pts-offset,offset=offset,sha=sha,version=ver,model=modelsha,source=r['rel_path'],camera=c,take=n)
 valid=(pose[:,:,2]>=.55)&(pose[:,:,3]>=.5)&(pose[:,:,0]>=x)&(pose[:,:,0]<x+u)&(pose[:,:,1]>=y)&(pose[:,:,1]<y+h)
 save(target,**common,xyvp=pose,valid=valid,hip_relative=relative,roi=[x,y,u,h]);save(ball,**common,xyrs=proposals)
 return n,c,N,round(valid[:,[23,24,25,26,27,28]].mean(),3),int(np.isfinite(proposals[:,0,0]).sum())
if __name__=='__main__':
 keys=[(n,c) for n in (sys.argv[1:] or TAKES) for c in CAMS];assert set(keys)<=set(M);start=time.time()
 with ProcessPoolExecutor(4) as e:
  for i,v in enumerate(e.map(capture,keys)):print(i+1,v,round(time.time()-start,1),flush=True)