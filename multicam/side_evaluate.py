"""Independent fixed camera-pair checks and a human review queue. No training export."""
from side_fuse import *
from side_review import synthetic_check

def main():
 synthetic_check();geo=np.load(Q/'geometry_unverified.npz');assert geo['calibration_sha']==digest(cal)
 r=geo['R'];records=[];stats=[];held={1:[],2:[]};legs=[23,24,25,26,27,28]
 for n in TAKES:
  g=np.load(H/'diagnostic3d'/(n+'.npz'));p=g['xy'];m=g['valid'];t=g['time'];tr=np.load(B/'tracks2d'/(n+'.npz'))['xyrs'];row={'take':n};ctrl=n in ['066','067'];
  for j in (1,2):
   fixed=m.copy();fixed[3-j]=False
   x,s,err,_=tri(p,fixed,r);k=3-j;v=((x-C[k])@r[k].T);valid=(s>0)&m[k]&(v[...,2]>0);v=np.nan_to_num(v);proj=cv.projectPoints(np.ascontiguousarray(v.reshape(-1,3)),np.zeros(3),np.zeros(3),K[k],D[k])[0].reshape(p[k].shape);diff=np.linalg.norm(proj-p[k],axis=-1);e=diff[:,legs][valid[:,legs]];label='check'+CAMS[k];row[label+'_N']=len(e);row[label+'_median_px']=round(float(np.median(e)),2) if len(e) else ''
   if int(n)%2==0:held[j].extend(e)
  stats.append(row);good=np.isfinite(g['xyz'][:,legs]).all((1,2));both=np.isfinite(tr[0,:,0])&np.isfinite(tr[1:,:,0]).any(0)
  for kind,mask in [('legs_visible_candidate',good),('ball_review',both&~np.full(len(t),ctrl))]:
   for l,h in np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])).reshape(-1,2):
    if h-l<(15 if kind.startswith('legs') else 3):continue
    ix=g['frame_index'];records.append(dict(take=n,kind=kind,start_s=round(float(t[l]),6),last_s=round(float(t[h-1]),6),frames=h-l,**{f'cam{c}_first_last':f'{ix[i,l]}:{ix[i,h-1]}' for i,c in enumerate(CAMS)},status='review_only'))
 tab(Q/'independent_pairs.csv',stats);tab(Q/'review_windows.csv',records)
 for j,v in held.items():print('held: 02+',CAMS[j],'check',CAMS[3-j],len(v),np.percentile(v,[50,90]))
 for k in ['legs_visible_candidate','ball_review']:
  s=[x for x in records if x['kind']==k];print(k,len(s),len(set(x['take'] for x in s)))
if __name__=='__main__':main()