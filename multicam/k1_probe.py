"""Kinematic diagnostic ONLY. No padding, no missing-point interpolation, no deployment."""
import json, csv, hashlib
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from refine import R, OUT, TASK, REPORT, TAG2, runs, TAKES, save, tab, digest

ROOT=Path(__file__).resolve().parents[1]
profile=json.loads((ROOT/'profiles/booster-k1.json').read_text())
xml=Path(profile['xml']).expanduser();model=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(model)
names=profile['joints'];assert len(names)==22 and names==[model.joint(j).name for j in range(1,model.njnt)]
home=np.array([profile['neutral'].get(n,0.) for n in names]);lo,hi=model.jnt_range[1:].T
floor=model.geom(profile['ground']).id;model.geom_margin[floor]=.35
sides=[[model.body(a).id for a in profile['sides'][s]['bodies']] for s in ('left','right')]
folder=R/'04_Retargeted/Booster_K1'/TAG2/'HOLD';folder.mkdir(parents=True,exist_ok=True)
indices=[11,12,13,14,15,16,23,24,25,26,27,28,31,32]

def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)

def solve(x):
    # Field +Y is forward; robot +Y is left. Fit upper/lower limb direction, not limb length.
    x=x[:,:,[1,0,2]]*np.array([1.,-1.,1.]);hip=x[:,23:25].mean(1)
    up=unit(x[:,11:13].mean(1)-hip);left=unit(x[:,11]-x[:,12]);forward=unit(np.cross(left,up));assert np.all(forward[:,0]>0)
    left=unit(np.cross(up,forward));rot=Rotation.from_matrix(np.stack([forward,left,up],axis=2))
    quat=rot.as_quat()[:,[3,0,1,2]];q=[];prev=home.copy();errors=[]
    length=np.median([np.linalg.norm(x[:,j]-x[:,j+2],axis=1)+np.linalg.norm(x[:,j+2]-x[:,j+4],axis=1) for j in [23,24]])
    assert .53<length<1.28
    d.qpos[:]=np.r_[[0,0,1,1,0,0,0],home];mj.mj_kinematics(model,d)
    h,k,f=sides[0][2:];scale=(np.linalg.norm(d.xpos[h]-d.xpos[k])+np.linalg.norm(d.xpos[k]-d.xpos[f]))/length
    pos=(hip-hip[0])*scale;pos[:,2]+=.58
    for i,z in enumerate(x):
        d.qpos[:7]=np.r_[[0.,0.,1.],quat[i]]
        targets=np.array([unit(z[b+j]-z[a+j]) for j in (0,1) for a,b in [(11,13),(13,15),(23,25),(25,27),(27,31)]])
        def loss(v):
            d.qpos[7:]=np.r_[home[:2],v];mj.mj_kinematics(model,d);axes=[]
            for j,(e,w,h,k,f) in enumerate(sides):
                spec=profile['sides'][('left','right')[j]]
                axes.extend([unit(d.xpos[w]-d.xpos[e]),d.xmat[w].reshape(3,3)@spec['forearm_axis'],unit(d.xpos[k]-d.xpos[h]),unit(d.xpos[f]-d.xpos[k]),d.xmat[f].reshape(3,3)@spec['toe_axis']])
            return np.r_[((axes-targets)*np.tile([.75,.55,1,1,.25],2)[:,None]).ravel(),.14*(v-home[2:]),.25*(v-prev[2:])]
        res=least_squares(loss,prev[2:],bounds=(lo[2:]+1e-5,hi[2:]-1e-5),max_nfev=24)
        prev=np.r_[home[:2],res.x];q.append(prev);errors.append(float(np.sqrt(np.mean(res.fun[:30]**2))))
    q=gaussian_filter1d(np.array(q),.85,axis=0);assert (q>=lo).all() and (q<=hi).all()
    coll=[];corr=[];feet=[];penetration=[]
    for i,v in enumerate(q):
        d.qpos[:]=np.r_[pos[i],quat[i],v];mj.mj_forward(model,d)
        gaps=[c.dist for c in d.contact if floor in c.geom];assert gaps
        dz=.001-min(gaps);pos[i,2]+=dz;corr.append(dz);d.qpos[2]=pos[i,2];mj.mj_forward(model,d)
        coll.append(any(floor not in c.geom and c.dist<-.002 for c in d.contact));penetration.append(max([0.]+[-c.dist for c in d.contact if floor in c.geom]));feet.append([d.xpos[s[-1]].copy() for s in sides])
    feet=np.array(feet);speed=np.linalg.norm(np.diff(feet[:,:,:2],axis=0),axis=2)*30;support=feet[:-1,:,2]<=np.min(feet[:-1,:,2],axis=1)[:,None]+.01
    return pos,quat,q,dict(scale=scale,max_direction_rms=max(errors),max_z_correction_m=np.max(np.abs(corr)),penetration_m=max(penetration),collision_frames=sum(coll),joint_speed_rad_s=np.max(abs(np.diff(q,axis=0)))*30,lower_ankle_speed_p90=float(np.percentile(speed[support],90)),lateral_m=pos[-1,1]-pos[0,1])

def main():
    result=[];fail=[]
    for n in TAKES:
        src=OUT/'skeleton'/(n+'.npz');f=np.load(src);t=f['time'];x=f['xyz'];ball=np.load(TASK/'ball_review'/(n+'.npz'))['observed']
        valid=f['legs_ok']&np.isfinite(x[:,indices]).all((1,2))
        for l,h in runs(valid):
            if h-l<30:continue
            key=f'{n}_{l:04d}_{h:04d}';ids=np.arange(l,h,2);assert np.max(abs(np.diff(t[ids])-1/30))<.001
            try:pos,quat,q,stats=solve(x[ids])
            except (AssertionError,ValueError) as e:fail.append(dict(key=key,reason='orientation_length_or_solver_review'));continue
            dst=folder/(key+'.npz');save(dst,root=pos,wxyz=quat,q=q,joints=names,source_frames=f['frame_index'][:,ids],time=t[ids],fps=30,status='hold',source_sha=digest(src),asset_sha=digest(xml))
            result.append(dict(key=key,take=n,start_s=t[l],end_s=t[ids[-1]],frames=len(ids),ball_candidate_frames=int(ball[ids].sum()),**stats,amp='hold'))
    assert result;tab(REPORT/'k1_qc.csv',result)
    if fail:tab(REPORT/'k1_exclusions.csv',fail)
    print('tested,excluded,takes,frames,collision-free',len(result),len(fail),len({r['take'] for r in result}),sum(r['frames'] for r in result),sum(r['collision_frames']==0 for r in result));print(result[:1])
if __name__=='__main__':main()
