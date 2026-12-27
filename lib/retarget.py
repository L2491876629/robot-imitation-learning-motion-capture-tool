"""Offline geometric retarget; outputs review candidates, never hardware commands."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt
import mujoco as mj

HERE=Path(__file__).resolve().parent


def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def read(a):
 if a.source_kind=='body25':
  raw=np.loadtxt(a.input).reshape(-1,26,3); t=np.arange(len(raw))/a.source_fps
  # OpenPose BODY_25 followed by the paper's center of mass. X/Y/Z in meters.
  x=raw[:,[0,2,3,4,9,10,11,22,5,6,7,12,13,14,19,8]]
  return t,x
 with np.load(a.input) as f:
  t=f['t_s']; h=f['hip_relative']; img=f['image']; wh=f['image_wh']
 inds=[0,12,14,16,24,26,28,32,11,13,15,23,25,27,31]
 good=(img[:,inds,3]>=a.visibility).all(1)&np.isfinite(h[:,inds,:3]).all((1,2))
 valid=np.flatnonzero(good)
 if len(valid)<4 or not good[[0,-1]].all() or np.diff(t[valid]).max()>.10:
  raise ValueError('missing/low-visibility important joints at endpoints or for >0.10s; recrop/reselect, do not bridge landing')
 h=PchipInterpolator(t[valid],h[valid,:,:3],axis=0)(t)
 hip=PchipInterpolator(t[valid],img[valid,23:25,:2].mean(1)*wh,axis=0)(t)
 # Static near-frontal camera, horizontal optical axis; no observed root depth.
 # Front of subject points toward camera; image right corresponds to subject left.
 xyz=h[:,inds][:,:,[2,0,1]]*np.array([-1,1,-1]); root=np.c_[np.zeros(len(t)),(hip[:,0]-hip[0,0])*a.mpp,-(hip[:,1]-hip[0,1])*a.mpp]
 xyz+=root[:,None,:]; return t,np.concatenate([xyz,root[:,None,:]],axis=1)

def qfix(r):
 q=r.as_quat()[:,[3,0,1,2]]
 for i in range(1,len(q)):
  if q[i]@q[i-1]<0:q[i]*=-1
 return q

def write(out,p,r,q,n,FPS):
 rotvel=np.empty_like(p); rotvel[1:-1]=(r[2:]*r[:-2].inv()).as_rotvec()*FPS/2
 rotvel[0]=(r[1]*r[0].inv()).as_rotvec()*FPS; rotvel[-1]=(r[-1]*r[-2].inv()).as_rotvec()*FPS
 data=dict(root_pos_w=p,root_quat_w=qfix(r),joint_pos=q,joint_vel=np.gradient(q,1/FPS,axis=0),root_lin_vel_w=np.gradient(p,1/FPS,axis=0),root_ang_vel_w=rotvel)
 assert all(np.isfinite(x).all() for x in data.values())
 np.savez_compressed(out,**{k:v.astype('float32') for k,v in data.items()},fps=np.array([FPS]),joint_names=np.array(n))

def main():
 p=argparse.ArgumentParser(); p.add_argument('input',type=Path); p.add_argument('output',type=Path); p.add_argument('--profile',type=Path,required=True); p.add_argument('--task',type=Path,required=True); p.add_argument('--source-kind',choices=['video-pose','body25'],required=True); p.add_argument('--source-fps',type=float); p.add_argument('--mpp',type=float); p.add_argument('--visibility',type=float); a=p.parse_args()
 profile=json.loads(a.profile.read_text()); task=json.loads(a.task.read_text()); FPS=task['fps']; a.slow=task['time_stretch']; a.visibility=task['visibility'] if a.visibility is None else a.visibility
 if a.source_kind=='video-pose' and not (a.mpp and a.mpp>0):p.error('calibrated --mpp required (static near-frontal video)')
 if a.source_kind=='body25' and not (a.source_fps and a.source_fps>0):p.error('positive --source-fps required for body25')
 if not (FPS>14 and a.slow>0 and 0<=a.visibility<=1):p.error('invalid rate, time stretch or visibility')
 xml=Path(profile['xml']).expanduser(); xml=xml if xml.is_absolute() else a.profile.parent/xml
 a.output.mkdir(parents=True,exist_ok=True); t,x=read(a); assert np.isfinite(x).all(); t=(t-t[0])*a.slow
 target=np.arange(int(np.floor(t[-1]*FPS))+1)/FPS; 
 if len(target)<10:raise ValueError('resampled clip needs at least 10 frames')
 x=PchipInterpolator(t,x,axis=0)(target); x=sosfiltfilt(butter(2,7,fs=FPS,output='sos'),x,axis=0)
 y=unit(np.mean(x[:5,8]-x[:5,1],axis=0)*[1,1,0]); forward=np.cross(y,[0,0,1]); basis=np.stack([forward,y,[0,0,1]],axis=1); x=x@basis
 hip=x[:,15]; shoulder=(x[:,1]+x[:,8])/2; zz=unit(shoulder-hip); yy=unit((x[:,8]-x[:,1])-np.sum((x[:,8]-x[:,1])*zz,axis=1,keepdims=True)*zz); xx=np.cross(yy,zz); r=Rotation.from_matrix(np.stack([xx,yy,zz],axis=-1))
 # Align early posture to a shared symmetric stand and freeze end after a controlled deceleration.
 def blend(u): u=np.clip(u,0,1);return u*u*(3-2*u)
 b=blend(target/.23); r=Rotation.from_rotvec(r.as_rotvec()*b[:,None]);
 model=mj.MjModel.from_xml_path(str(xml)); d=mj.MjData(model)
 if model.njnt<2 or int(model.jnt_type[0])!=int(mj.mjtJoint.mjJNT_FREE) or any(t!=mj.mjtJoint.mjJNT_HINGE for t in model.jnt_type[1:]) or model.jnt_bodyid[0]!=model.body(profile['root']).id: raise ValueError('expected one leading floating root and hinge joints')
 names=[model.joint(i).name for i in range(1,model.njnt)];
 if names!=profile['joints']:raise ValueError('profile joint order does not match MJCF')
 lo0,hi0=model.jnt_range[1:].T; flip=np.diag([1,-1,1]); axes=model.jnt_axis[1:]; order=[]; signs=[]
 if not model.jnt_limited[1:].all():raise ValueError('all robot hinges must declare bounds')
 if task['mirror']:
  for i,n in enumerate(names):
   j=names.index(profile['mirror'][n]); sign=axes[i]@(-flip@axes[j]);
   if not np.isclose(abs(sign),1,atol=1e-4):raise ValueError(f'incompatible mirror axis: {n}')
   order.append(j); signs.append(round(sign))
  if not all(order[order[i]]==i and signs[i]*signs[order[i]]==1 for i in range(len(names))):raise ValueError('mirror must be an involution')
  ol=lo0[order]*signs; oh=hi0[order]*signs; lo=np.maximum(lo0,np.minimum(ol,oh)); hi=np.minimum(hi0,np.maximum(ol,oh))
 else: lo,hi=lo0,hi0
 home=np.array([profile['neutral'].get(n,0.) for n in names]); fixed=[names.index(n) for n in profile['fixed_joints']]
 if np.any(lo+1e-5>=hi-1e-5) or np.any(home<lo) or np.any(home>hi):raise ValueError('invalid neutral pose or mirror limits')
 pairs=[]
 for side,j in [('right',1),('left',8)]:
  spec=profile['sides'][side]; ids=[model.body(v).id for v in spec['bodies']]
  pairs.append((ids,[unit(x[:,j+1]-x[:,j]),unit(x[:,j+2]-x[:,j+1]),unit(x[:,j+4]-x[:,j+3]),unit(x[:,j+5]-x[:,j+4]),unit(x[:,j+6]-x[:,j+5])],spec['forearm_axis'],spec['toe_axis']))
 p=(hip-hip[0])*task['root_scale']; p[:,2]+=task['root_height']; p*=b[:,None];p[:,2]+=(1-b)*task['root_height']
 q=[]; prev=home.copy(); errors=[]; quats=qfix(r); d.qpos[:3]=[0,0,1.];
 for i,quat in enumerate(quats):
  d.qpos[3:7]=quat
  def err(v):
   d.qpos[7:]=v; mj.mj_kinematics(model,d); err=[]
   for (e,w,h,n,f),ts,fa,ta in pairs:
    hand=d.xmat[w].reshape(3,3)@fa; foot=d.xmat[f].reshape(3,3)@ta
    actual=[unit(d.xpos[w]-d.xpos[e]),hand,unit(d.xpos[n]-d.xpos[h]),unit(d.xpos[f]-d.xpos[n]),foot]
    err.extend((np.asarray(actual)-np.array(ts)[:,i])*np.array([1., .85,1.,1.,.30])[:,None]);
   return np.r_[np.ravel(err),.11*(v-home),.23*(v-prev)]
  result=least_squares(err,prev,bounds=(np.maximum(lo+1e-5,prev-.17),np.minimum(hi-1e-5,prev+.17)),max_nfev=30); prev=result.x; q.append(home+(prev-home)*b[i]); errors.append(float(np.sqrt(np.mean(result.fun[:30]**2))))
 q=sosfiltfilt(butter(2,4.5,fs=FPS,output="sos"),np.array(q),axis=0); q=np.clip(q,lo,hi); q[:,fixed]=home[fixed]; q[:2]=home
 # Prevent penetration with ground contact distances; use an envelope so lifting is continuous.
 ground=model.geom(profile['ground']).id; lift=np.zeros(len(q)); model.geom_margin[ground]=.008;
 for i in range(len(q)):
  d.qpos[:]=np.r_[p[i],quats[i],q[i]]; mj.mj_forward(model,d)
  lift[i]=max([0.]+[-c.dist+.002 for c in d.contact if ground in c.geom])
 support=np.max([np.maximum(0,np.interp(np.arange(len(q))+j,np.arange(len(q)),lift)-.008*abs(j)) for j in range(-8,9)],axis=0)
 p[:,2]+=support
 # Seat the final pose on its closest collision surface; use a continuous end blend.
 for i in range(max(0,len(q)-8) if task['settle_tail'] else len(q),len(q)):
  d.qpos[:]=np.r_[p[i],quats[i],q[i]]; saved=model.geom_margin[ground];model.geom_margin[ground]=.24;mj.mj_forward(model,d)
  gaps=[float(c.dist) for c in d.contact if ground in c.geom];model.geom_margin[ground]=saved
  if gaps:p[i,2]-=max(0,min(gaps)-.002)*blend((i-len(q)+8)/7)
 # Short zero-velocity blending at both ends, no autoregressive hold during the active clip.
 f=np.r_[np.arange(10)*0.,np.arange(len(q)), np.full(15,len(q)-1)].astype(int); p=p[f]; q=q[f]; r=r[f]
 direct='left' if p[-1,1]>p[0,1] else 'right'; other='right' if direct=='left' else 'left'
 inputs=[(direct if task['mirror'] else 'original',p,r,q)]
 if task['mirror']:
  mirrored=q[:,order]*signs
  if not np.allclose(mirrored[:,order]*signs,q):raise ValueError('mirror round-trip mismatch')
  inputs.append((other,p@flip,Rotation.from_matrix(flip@r.as_matrix()@flip),mirrored))
 report=dict(status='candidate_only',source_kind=a.source_kind,source=a.input.name,source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),fps=FPS,time_stretch=a.slow,frames=len(q),source_side=direct,lateral_displacement_m=float(p[-1,1]-p[0,1]),ik_direction_rms_max=max(errors),ground_correction_max_m=float(max(support)),source_duration_s=float(t[-1]/a.slow),clips={});
 for side,pos,rot,joints in inputs:
  assert (joints>=lo-1e-5).all() and (joints<=hi+1e-5).all()
  g=[]; sc=[]; body=[]; rq=qfix(rot)
  for i in range(len(joints)):
   d.qpos[:]=np.r_[pos[i],rq[i],joints[i]];mj.mj_forward(model,d)
   for c in d.contact:
    if ground in c.geom:
     if c.dist<0:g.append(float(c.dist))
     if c.dist<=.006:body.append((i,model.body(model.geom_bodyid[next(j for j in c.geom if j!=ground)]).name))
    elif c.dist<-.002:sc.append((i,round(float(c.dist),4),*[model.body(model.geom_bodyid[j]).name for j in c.geom]))
  report['clips'][side]=dict(penetration_max_m=-min(g+[0]),self_collision_frames=len(set(v[0] for v in sc)),self_collision_examples=sc[:8],floor_contact_examples=body[:8],end_contact_bodies=sorted(set(b for i,b in body if i==len(joints)-1)),head_ground_frames=len(set(i for i,b in body if 'head' in b)),joint_speed_peak=float(np.abs(np.gradient(joints,1/FPS,axis=0)).max()))
  write(a.output/f'candidate_{side}.npz',pos,rot,joints,names,FPS)
  np.savetxt(a.output/f'candidate_{side}.csv',np.c_[pos,rq[:,[1,2,3,0]],joints],delimiter=',',fmt='%.8f');
 (a.output/'qc.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
 np.savez_compressed(a.output/'human_aligned.npz',xyz=x,t_s=target)

if __name__=='__main__':main()
