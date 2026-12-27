"""3-view diagnostics, NOT training data. World: keeper-right, forward, up."""
from side_capture import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from itertools import combinations
cal=R/'00_Metadata/calibration/20261220_v1/intrinsics.json';cams=json.loads(cal.read_text())['cameras'];K=np.array([cams[c]['K_1920x1080'] for c in CAMS]);D=np.array([cams[c]['dist'] for c in CAMS]);C=np.array([[1.6,5,.96],[4,.5,.96],[-4,.5,.96]])
fwd=np.array([[0,-1.,0],[-1,0,0],[1,0,0]]);down=np.tile([0.,0.,-1.],(3,1));base=np.stack([np.cross(down,fwd),down,fwd],1);assert np.allclose(np.linalg.det(base),1)
def rot(x):return Rotation.from_rotvec(x.reshape(3,3)).as_matrix()@base
def rays(a,k):
 x=cv.undistortPoints(np.ascontiguousarray(a.reshape(-1,1,2),dtype='d'),K[k],D[k]).reshape(a.shape);v=np.concatenate((x,np.ones_like(x[...,:1])),axis=-1);return v/np.linalg.norm(v,axis=-1,keepdims=True)
def load(n):
 times=[];frames=[];poses=[];masks=[];balls=[];end=[];channels=[]
 for c in CAMS:
  with np.load(H/'pose2d'/n/(c+'.npz')) as f,np.load(B/'candidates'/n/(c+'.npz')) as b:
   assert str(f['sha'])==str(b['sha'])==M[n,c]['sha256'] and np.array_equal(f['pts'],b['pts']) and len(f['pts'])==int(M[n,c]['nb_frames']);a=f['xyvp'];v=f['valid'];t=f['time'];assert np.all(np.diff(t)>0)
   assert float(f['offset'])==float(W[n]['cam'+str(int(c))+'_start_s']);channels.append((t,a,v,b['xyrs']))
 # re-intersect 3 original PTS spans; clock origin remains five-view window start
 t0=max(ch[0][0] for ch in channels);t1=min(ch[0][-1] for ch in channels);T=channels[0][0];T=T[(T>=t0)&(T<=t1)];assert len(T)>1
 for j,(t,a,v,b) in enumerate(channels):
  idx=np.searchsorted(t,T).clip(1,len(t)-1);idx-=abs(t[idx-1]-T)<abs(t[idx]-T);frames.append(idx);times.append(t[idx]);a=a[idx];v=v[idx];b=b[idx];assert np.max(abs(t[idx]-T))<.009
  # reject small background person, edge and abrupt detector jumps; preserve original observations separately
  mid=a[:,23:25,:2].mean(1);span=mid[:,1]-a[:,11:13,1].mean(1);lo=(125,65,130)[j];hi=(390,290,565)[j];ok=(span>lo)&(span<hi)&(mid[:,0]>(600,600,595)[j])&(mid[:,0]<(1910,1330,1540)[j]);v&=ok[:,None]&(a[:,:,0]>8)&(a[:,:,0]<1912)&(a[:,:,1]>8)&(a[:,:,1]<1072);poses.append(a[:,:,:2]);masks.append(v);balls.append(b)
 return T,np.array(frames),np.array(times),np.array(poses),np.array(masks),np.array(balls)
def fit(data):
 # one constrained fit for the session, never fit on even IDs
 pairs=[]
 for i,j in combinations(range(3),2):
  buf=[]
  for n,(_,_,_,p,m,_) in data.items():
   if int(n)%2==0:continue
   a=p[:,::12][:,:,[0,11,12,23,24,25,26,27,28]];v=m[:,::12][:,:,[0,11,12,23,24,25,26,27,28]];good=v[i]&v[j];buf.append(np.stack([a[i][good],a[j][good]],1))
  b=np.concatenate(buf);pairs.append((i,j,rays(b[:,0],i),rays(b[:,1],j)))
 def residual(x):
  r=rot(x);vals=[x.reshape(3,3).ravel()*200]
  for i,j,u,v in pairs:
   q=np.cross(u@r[i],v@r[j]);vals.append((q@(C[i]-C[j]))/np.linalg.norm(C[i]-C[j])*1000)
  return np.concatenate(vals)
 limit=np.deg2rad([15,6,7]*3);z=least_squares(residual,np.zeros(9),bounds=(-limit,limit),loss='soft_l1',f_scale=6,max_nfev=65);assert z.success;return rot(z.x),np.rad2deg(z.x)
def tri(p,m,r):
 # require frontal + side. rays in world. reject bad geometry / negative depth.
 a=np.array([rays(p[i],i)@r[i] for i in range(3)]);candidates=[]
 for j in (1,2):
  u,v=a[0],a[j];w=C[j]-C[0];dot=np.sum(u*v,-1);den=np.maximum(1-dot**2,1e-8);s=(u@w-dot*(v@w))/den;h=(dot*(u@w)-v@w)/den
  X=(C[0]+u*s[...,None]+C[j]+v*h[...,None])/2;good=m[0]&m[j]&(den>.16)&(s>0)&(h>0)&(abs(X[...,0])<4)&(abs(X[...,1])<3.5)&(X[...,2]>-.25)&(X[...,2]<2.6)
  errs=[]
  for i in range(3):
   cam=(X-C[i])@r[i].T;proj=cv.projectPoints(np.ascontiguousarray(cam.reshape(-1,3)),np.zeros(3),np.zeros(3),K[i],D[i])[0].reshape(p[i].shape);errs.append(np.linalg.norm(proj-p[i],axis=-1))
  errs=np.array(errs);cost=np.maximum(errs[0],errs[j]);cost[~good]=np.inf;candidates.append((cost,X,errs))
 q=candidates[0][0]<=candidates[1][0];cost=np.minimum(*[o[0] for o in candidates]);x=np.where(q[...,None],candidates[0][1],candidates[1][1]);other=np.where(q,candidates[0][2][2],candidates[1][2][1]);other[~(m[1]&m[2]&np.isfinite(cost))]=np.nan
 use=cost<=25;x[~use]=np.nan;return x,np.where(use,np.where(q,4,5),0),cost,other
def track(b,j,t):
 # time-linked 2D proposals, only moving tracklets, no interpolation
 a=b.copy();x,y,r,s=a.transpose(2,0,1);good=(r>=(27,9,20)[j])&(y>(770,590,625)[j])&(s>.49);N=len(t);out=np.full((N,4),np.nan,'f');tracks=[];active=[]
 for k in range(N):
  active=[tr for tr in active if k-tr[-1][0]<=4];pairs=[]
  for i,tr in enumerate(active):
   h,z=tr[-1];v=(z[:2]-tr[-2][1][:2])/(h-tr[-2][0]) if len(tr)>1 else np.zeros(2)
   for u in np.where(good[k])[0]:
    w=a[k,u];err=np.linalg.norm(w[:2]-z[:2]-v*(k-h));ratio=abs(np.log(w[2]/z[2]));
    if err<(23,14,32)[j]+(k-h)*(20,12,22)[j] and ratio<.65:pairs.append((err+20*ratio,i,u))
  used=set();taken=set()
  for _,i,u in sorted(pairs):
   if i in used or u in taken:continue
   active[i].append((k,a[k,u]));used.add(i);taken.add(u)
  for u in np.where(good[k])[0]:
   if u not in taken:tr=[(k,a[k,u])];tracks.append(tr);active.append(tr)
 for tr in sorted(tracks,key=len):
  if len(tr)<5:continue
  ix,v=zip(*tr);v=np.array(v);span=np.linalg.norm(np.ptp(v[:,:2],axis=0));dist=np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).sum()
  if span>max((60,42,85)[j],2*np.median(v[:,2])) and span/dist>.22 and np.mean(v[:,3])>.56:out[list(ix)]=v
 return out
def main():
 ns=sys.argv[1:] or TAKES;assert set(ns)<=set(TAKES);data={n:load(n) for n in ns};r,degs=fit(data);test=len(ns)<41;report=[];events=[];V.mkdir(exist_ok=True,parents=True);Q.mkdir(exist_ok=True,parents=True)
 print('rot delta deg',degs.round(2));print('total',len(ns));
 for n,(t,f,tt,p,m,b) in data.items():
  x,sel,err,other=tri(p,m,r);joints=[23,24,25,26,27,28];vis=sel[:,joints]>0;tr=np.array([track(b[j],j,t) for j in range(3)]);ball=np.isfinite(tr[:,:,0]);control=n in ('066','067');two=ball[0]&ball[1:].any(0);res=other[:,joints];res=res[np.isfinite(res)&vis];dur=float(t[-1]-t[0]);row=dict(take=n,group='footwork' if control else 'block_attempt',split='holdout' if int(n)%2==0 else 'fit',frames=len(t),seconds=round(dur,3),leg_points=int(vis.sum()),all_six=int(vis.all(1).sum()),leg_ratio=round(vis.mean(),4),third_checks=len(res),third_med_px=round(float(np.median(res)),2) if len(res) else '',ball02=int(ball[0].sum()),ball04=int(ball[1].sum()),ball05=int(ball[2].sum()),ball_front_side=int(two.sum()),sync='candidate',amp='hold');report.append(row)
  if not test:
   save(H/'diagnostic3d'/(n+'.npz'),xyz=x,side=sel,err_px=err,other_px=other,time=t,frame_index=f,observed_time=tt,xy=p,valid=m,cameras=CAMS,approval='hold');save(B/'tracks2d'/(n+'.npz'),xyrs=tr,time=t,frame_index=f,control=control,approval='review');events.append(dict(take=n,group=row['group'],support_foot='unknown',contact_foot='none_expected' if control else 'unknown',contact_interval_s='',result='not_applicable' if control else 'unreviewed',task_label_status='hold',amp_status='hold',train_allowed='unknown'))
 if not test:
  save(Q/'geometry_unverified.npz',C=C,R=r,K=K,dist=D,rot_delta_deg=degs,cameras=CAMS,calibration_sha=digest(cal),approval='hold');tab(Q/'quality.csv',report);tab(B/'events.csv',events)
 for split in ['fit','holdout']:
  L=[z for z in report if z['split']==split];print(split,len(L),{k:sum(z[k] for z in L) for k in ['frames','all_six','ball_front_side']},'third med',np.median([z['third_med_px'] for z in L if z['third_med_px']!='']))
 print(report[:2]);print(report[-1])
if __name__=='__main__':main()