import argparse, hashlib, json, subprocess
from pathlib import Path
import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks.python import vision, BaseOptions

p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('output',type=Path); p.add_argument('--model',type=Path,default=Path.home()/'robot_motion_reference/models/pose_landmarker_lite.task'); p.add_argument('--start',type=float,default=0); p.add_argument('--end',type=float,default=float('inf')); p.add_argument('--crop',type=int,nargs=4,metavar=('X','Y','W','H')); a=p.parse_args()
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(a.video)]))
t=np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']]); t-=t[0]
if np.any(np.diff(t)<=0): raise ValueError('non-increasing PTS; re-encode a CFR working copy')
a.output.mkdir(parents=True,exist_ok=True); cap=cv2.VideoCapture(str(a.video)); video=None; pts=[]; coords=[]; world=[]; ids=[]
sel=np.flatnonzero((t>=a.start)&(t<a.end)); preview_fps=float(1/np.median(np.diff(t)))
if len(sel)<2: raise ValueError('clip has fewer than two frames')
try:
 with vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(a.model)),running_mode=vision.RunningMode.VIDEO,num_poses=1)) as model:
  prev=-1
  for i,ti in enumerate(t):
   ok,bgr=cap.read()
   if not ok: raise ValueError(f'decoder stopped at source frame {i}')
   if i>sel[-1]: break
   if i<sel[0]: continue
   if a.crop:
    x,y,w,h=a.crop
    if min(x,y)<0 or min(w,h)<=0 or y+h>bgr.shape[0] or x+w>bgr.shape[1]: raise ValueError('crop outside frame')
    bgr=bgr[y:y+h,x:x+w].copy()
   if video is None:
    video=cv2.VideoWriter(str(a.output/'overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),preview_fps,(bgr.shape[1],bgr.shape[0]))
    if not video.isOpened(): raise RuntimeError('could not create preview')
   ms=max(prev+1,round(1000*ti)); prev=ms
   res=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),ms)
   def arr(lm): return np.array([[v.x,v.y,v.z,v.visibility] for v in lm])
   l=arr(res.pose_landmarks[0]) if res.pose_landmarks else np.full((33,4),np.nan)
   s=arr(res.pose_world_landmarks[0]) if res.pose_world_landmarks else np.full((33,4),np.nan)
   pix=np.rint(l[:,:2]*np.array(bgr.shape[1::-1])); good=np.isfinite(l).all(1)&(l[:,3]>=.5)
   for u,v in [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),(27,31),(28,32)]:
    if good[u] and good[v]: cv2.line(bgr,tuple(pix[u].astype(int)),tuple(pix[v].astype(int)),(40,230,80),2)
   cv2.putText(bgr,f'{i} | {ti:.3f}s',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2); video.write(bgr)
   pts.append(ti); coords.append(l); world.append(s); ids.append(i)
finally:
 cap.release()
 if video is not None: video.release()
coords,world=np.array(coords),np.array(world); assert len(ids)==len(sel)
np.savez_compressed(a.output/'human_pose.npz',source_frame=ids,t_s=pts,image=coords,hip_relative=world,image_wh=np.array([bgr.shape[1],bgr.shape[0]]))
meta=dict(source=a.video.name,sha256=hashlib.file_digest(a.video.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(a.video.read_bytes()).hexdigest(),crop=a.crop,model=a.model.name,model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),frames=len(ids),detected=int(np.isfinite(world[:,23,0]).sum()),low_visibility=int((~(coords[:,11:33,3]>=.5).all(1)).sum()),root='not calibrated',preview_fps=preview_fps)
(a.output/'extract.json').write_text(json.dumps(meta,indent=2)); print(meta)
if not meta['detected']: raise SystemExit(2)
