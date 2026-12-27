from side_capture import *
from collections import Counter
L=table(Q/'quality.csv');assert [a['take'] for a in L]==TAKES
assert [a['take'] for a in table(B/'events.csv')]==TAKES
N=0;held=[];legs=[23,24,25,26,27,28];counts=Counter();check=[]
for r in L:
 n=r['take'];g=np.load(H/'diagnostic3d'/(n+'.npz'));t=g['time'];tr=np.load(B/'tracks2d'/(n+'.npz'));assert np.array_equal(t,tr['time']) and len(t)==int(r['frames']);x=g['xyz'];assert x.shape==(len(t),33,3) and np.all(np.diff(t)>0);assert np.array_equal(np.isfinite(x).all(-1),g['side']>0)
 for j,c in enumerate(CAMS):
  with np.load(H/'pose2d'/n/(c+'.npz')) as f,np.load(B/'candidates'/n/(c+'.npz')) as b:
   m=int(M[n,c]['nb_frames']);assert f['xyvp'].shape==(m,33,4) and b['xyrs'].shape==(m,6,4) and str(f['sha'])==str(b['sha'])==M[n,c]['sha256'];assert np.allclose(f['time'][g['frame_index'][j]],g['observed_time'][j]);N+=m;counts[c]+=m
 if r['split']=='holdout':
  e=g['other_px'][:,legs];held.extend(e[(g['side'][:,legs]>0)&np.isfinite(e)])
 check.append((n,int(r['all_six'])/len(t),int(r['ball_front_side'])))
print('input',N,counts,'groups',len(check),'total,all6',sum(int(r['frames']) for r in L),sum(int(r['all_six']) for r in L),'err',len(held),np.percentile(held,[50,90]));print('noncontrol ball both>=1,>=10',sum(x[2]>0 for x in check[2:]),sum(x[2]>=10 for x in check[2:]),'controls',check[:2]);print('low',sorted(check,key=lambda x:x[1])[:5]);print('high',sorted(check,key=lambda x:-x[2])[:5]);print('no ball overlap',[x[0] for x in check[2:] if not x[2]])
for p in [H/'pose2d',B/'candidates',H/'diagnostic3d',B/'tracks2d',V]:print(p,len(list(p.rglob('*.mp4' if p==V else '*.npz'))))