import argparse
from pathlib import Path
import subprocess
import numpy as np, mujoco as mj
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
m=mj.MjModel.from_xml_path(str(a.xml));d=mj.MjData(m)
files=sorted(a.folder.glob('candidate_*.npz')); clips=[dict(np.load(x)) for x in files]; assert 1 <= len(files) <= 2; width=480*len(files); fps=float(clips[0]['fps'].item())
cam=mj.MjvCamera();cam.distance=2.2;cam.azimuth=0;cam.elevation=-16;cam.lookat[:]=[.02,0,.45]
out=a.folder/'robot_preview.mp4'; args=['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x360','-framerate',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(out)]
with mj.Renderer(m,height=360,width=480) as r, subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
 for i in range(len(clips[0]['joint_pos'])):
  ims=[]
  for c in clips:
   d.qpos[:]=np.r_[c['root_pos_w'][i],c['root_quat_w'][i],c['joint_pos'][i]];mj.mj_forward(m,d);r.update_scene(d,camera=cam);ims.append(r.render().copy())
  enc.stdin.write(np.concatenate(ims,axis=1).tobytes())
 enc.stdin.close(); assert enc.wait()==0
print(out)
