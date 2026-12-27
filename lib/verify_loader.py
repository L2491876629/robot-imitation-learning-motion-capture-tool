import sys, json
from pathlib import Path
import mujoco, numpy as np, torch
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics
m=mujoco.MjModel.from_xml_path(sys.argv[1]); profile=json.loads(Path(sys.argv[2]).read_text()); names=profile['tracked_bodies']; assert names[0]==profile['root']
b=np.array([m.body(n).id for n in names]); fk=ForwardKinematics(m,torch.tensor(b),torch.tensor(m.jnt_qposadr[1:]),torch.arange(len(b)))
files=sys.argv[4:]; d=MotionLoader(files,fk); assert d.fps==float(sys.argv[3])
ends=d.motion_ends.tolist(); assert ends==np.cumsum([len(np.load(x)['joint_pos']) for x in files]).tolist()
frames=torch.tensor([0,*[j-1 for j in ends],*ends[:-1]]); states=d.body_state(frames); assert all(torch.isfinite(x).all() for x in states)
data=mujoco.MjData(m)
for i,f in enumerate(frames):
 data.qpos[:]=np.r_[d.root_pos_w[f],d.root_quat_w[f],d.joint_pos[f]]; mujoco.mj_forward(m,data)
 np.testing.assert_allclose(states[0][i].numpy(),data.xpos[b],atol=1e-6)
if len(files)==2:
 assert torch.allclose(d.joint_pos[0],d.joint_pos[ends[0]]); assert not torch.allclose(d.joint_pos[ends[0]-1], d.joint_pos[ends[1]-1]); print('shared initial joints; distinct terminal joints')
print('PASS',d.motion_names,'exclusive clip ends',ends,'FPS',d.fps,'FK',tuple(states[0].shape))
