"""Session-specific side-block refinement. Never writes training releases."""
from side_fuse import CAMS, TAKES, R, H, Q, B, K, D, C, W, cal, tri, rot, rays, load, save, tab, digest
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.ndimage import median_filter, gaussian_filter1d
from itertools import combinations
import json

TAG2='side_066_106_v2'
OUT=R/'02_HumanMotion'/TAG2
TASK=R/'03_TaskAnnotations'/TAG2
REPORT=R/'06_QualityControl/reports'/TAG2
LEGS=[23,24,25,26,27,28]
BONES=[(23,25),(25,27),(24,26),(26,28)]

def runs(ok):
    return np.flatnonzero(np.diff(np.r_[0,ok.astype(int),0])).reshape(-1,2)

def denoise(p,mask):
    clean=p.copy(); m=mask.copy()
    for j in range(3):
        for k in range(33):
            for l,h in runs(mask[j,:,k]):
                if h-l<3: m[j,l:h,k]=False;continue
                a=p[j,l:h,k];mid=median_filter(a,(3,1),mode='nearest')
                spike=np.linalg.norm(a-mid,axis=1)>[30,18,35][j]
                m[j,l:h,k]&=~spike
                clean[j,l:h,k]=gaussian_filter1d(np.where(spike[:,None],mid,a),.85,axis=0,mode='nearest')
    return clean,m

def fit(data):
    # Keep centers, intrinsics, and angular bounds fixed. Use midpoints to suppress left/right flips.
    pairs=[]
    for i,j in combinations(range(3),2):
        buf=[]
        for n,(p,m) in data.items():
            if int(n)%2==0: continue
            a=p[:,::6];v=m[:,::6];z=[0,11,23,25,27];w=[0,12,24,26,28]
            mid=(a[:,:,z]+a[:,:,w])/2;good=v[:,:,z]&v[:,:,w];ok=good[i]&good[j]
            buf.append(np.stack([mid[i][ok],mid[j][ok]],1))
        b=np.concatenate(buf);pairs.append((i,j,rays(b[:,0],i),rays(b[:,1],j)))
    def residual(x):
        r=rot(x);vals=[x*250]
        for i,j,u,v in pairs:
            b=C[i]-C[j];b/=np.linalg.norm(b);a=u@r[i];d=v@r[j];h=np.cross(b,a);f=np.cross(b,d)
            vals.append(1000*np.sum(h*d,axis=1)/np.sqrt(np.sum(h*h+f*f,axis=1)+1e-6))
        return np.concatenate(vals)
    bounds=np.deg2rad([15,6,7]*3)
    z=least_squares(residual,np.zeros(9),bounds=(-bounds,bounds),loss='soft_l1',f_scale=4,max_nfev=100)
    assert z.success
    return rot(z.x),np.rad2deg(z.x)

def project(X,j,r):
    v=(X-C[j])@r[j].T
    with np.errstate(invalid='ignore'):
        pix=cv.projectPoints(np.ascontiguousarray(v.reshape(-1,3)),np.zeros(3),np.zeros(3),K[j],D[j])[0].reshape(*X.shape[:-1],2)
    pix[~(v[...,2]>0)]=np.nan
    return pix

def validate(data):
    old=np.load(Q/'geometry_unverified.npz');assert str(old['calibration_sha'])==digest(cal)
    clean={n:denoise(d[3],d[4]) for n,d in data.items()};_,trial=fit(clean)
    angles=old['rot_delta_deg']*.65+trial*.35
    r=rot(np.deg2rad(angles))
    print('rotation corrections',angles.round(3));stats=[];results=[]
    for n,(t,f,tt,p,m,b) in data.items():
        for j in (1,2):
            k=3-j;errors=[]
            for a,mask,rs in [(p,m,old['R']),(*clean[n],r)]:
                fixed=mask.copy();fixed[k]=False
                x=tri(a,fixed,rs)[0][:,LEGS];err=np.linalg.norm(project(x,k,rs)-p[k][:,LEGS],axis=-1)
                err[~m[k][:,LEGS]]=np.nan;errors.append(err)
            e=np.stack(errors,-1);ix=np.isfinite(e).all(-1);paired=e[ix];stats.append(dict(take=n,test_cam=CAMS[k],split='test' if int(n)%2==0 else 'fit',old=int(np.isfinite(e[...,0]).sum()),new=int(np.isfinite(e[...,1]).sum()),common=len(paired),before=round(float(np.median(paired[:,0])),3) if len(paired) else '',after=round(float(np.median(paired[:,1])),3) if len(paired) else ''))
            if int(n)%2==0:results.append((k,e))
    tab(REPORT/'pair_check.csv',stats);metrics=[]
    for k in [1,2]:
        e=np.concatenate([x for j,x in results if j==k]);paired=e[np.isfinite(e).all(-1)];percent=np.percentile(paired,[50,90],axis=0)
        row=dict(camera=CAMS[k],old_count=int(np.isfinite(e[...,0]).sum()),new_count=int(np.isfinite(e[...,1]).sum()),common=len(paired),median_before=percent[0,0],median_after=percent[0,1],p90_before=percent[1,0],p90_after=percent[1,1]);metrics.append(row);print(row)
    tab(REPORT/'paired_summary.csv',metrics)
    save(REPORT/'orientation_trial.npz',C=C,R=r,rot_delta_deg=angles,K=K,dist=D,calibration_sha=digest(cal),status='hold')
    return clean,r

def length_cv(x):
    v=[]
    for a,b in BONES:
        d=np.linalg.norm(x[:,a]-x[:,b],axis=1);d=d[np.isfinite(d)]
        if len(d)>10:v.append(np.std(d)/np.mean(d))
    return float(np.median(v)) if v else np.nan

def stable(x,t):
    # No gap filling. Fit each contiguous piece with robust length regularization.
    y=x.copy();confidence=np.isfinite(x[...,0]);ref=[]
    for l,h in BONES:
        size=np.linalg.norm(x[:,l]-x[:,h],axis=1);ok=(size>.22)&(size<.65)
        ref.append(np.median(size[ok]) if ok.sum()>=10 else np.nan)
    for k in range(33):
        for a,b in runs(confidence[:,k]):
            if b-a<3:continue
            raw=x[a:b,k];med=median_filter(raw,(3,1),mode='nearest');bad=np.linalg.norm(raw-med,axis=1)>.08
            y[a:b,k]=gaussian_filter1d(np.where(bad[:,None],med,raw),1.1,axis=0,mode='nearest');confidence[a:b,k]&=~bad
    y[~confidence]=np.nan
    for _ in range(5):
        for (l,h),target in zip(BONES,ref):
            if not np.isfinite(target):continue
            vec=y[:,h]-y[:,l];size=np.linalg.norm(vec,axis=1);ok=(size>.2)&(size<.7)
            step=vec[ok]*((size[ok]-target)/size[ok])[:,None]*.25
            y[ok,l]+=step;y[ok,h]-=step
    mask=np.isfinite(y[:,LEGS,0]).all(-1);speed=np.linalg.norm(np.diff(y[:,LEGS],axis=0),axis=-1)
    mask[1:]&=~np.any(speed>.05,axis=1)
    for (l,h),target in zip(BONES,ref):
        mask&=abs(np.linalg.norm(y[:,l]-y[:,h],axis=1)-target)<target*.12
    return y,mask,np.array(ref)

def main():
    data={n:load(n) for n in TAKES};clean,r=validate(data);stats=[];windows=[];events=[]
    for n,(t,f,tt,p,m,_) in data.items():
        a,valid=clean[n];x,side,cost,other=tri(a,valid,r);y,ok,bones=stable(x,t)
        assert not np.any(np.isfinite(y)&~np.isfinite(x))
        old=np.load(H/'diagnostic3d'/(n+'.npz'));assert np.array_equal(old['frame_index'],f)
        with np.load(B/'tracks2d'/(n+'.npz')) as z:tr=z['xyrs'];assert np.array_equal(z['time'],t)
        # Keep raw candidates. Require reprojection agreement, plausible visible footprint, and temporal support.
        present=np.isfinite(tr[:,:,0]);bp=tr[:,:,:2][:,:,None,:];bx,bs,bc,_=tri(bp,present[:,:,None],r);bx=bx[:,0];bs=bs[:,0];bc=bc[:,0];hit=(bs>0)&(bx[:,2]>-.05)&(bx[:,2]<1.3)
        for j in range(3):
            used=(bs>0) if j==0 else bs==int(CAMS[j]);z=((bx-C[j])@r[j].T)[:,2];radius=tr[j,:,2]*z/K[j,0,0];hit&=~used|((radius>.045)&(radius<.17))
        for l,h in runs(hit):
            if h-l<3:hit[l:h]=False
        bx[~hit]=np.nan;bs[~hit]=0
        save(TASK/'ball_review'/(n+'.npz'),time=t,xyz=bx,side=bs,raw_pair_error=bc,source_frames=f,observed=hit,status='unconfirmed')
        save(OUT/'skeleton'/(n+'.npz'),time=t,raw_xyz=x,xyz=y,side=side,valid=np.isfinite(y[...,0]),legs_ok=ok,rest_lengths=bones,frame_index=f,observed_time=tt,xy=a,valid2d=valid,err_px=cost,other_px=other,status='hold')
        for l,h in runs(ok):
            if t[h-1]-t[l]<.45:continue
            windows.append(dict(take=n,start=l,stop_exclusive=h,first_s=t[l],last_s=t[h-1],frames=h-l,ball_overlap=int(hit[l:h].sum()),amp='hold'))
        for l,h in runs(hit):
            events.append(dict(take=n,start_s=t[l],last_s=t[h-1],front_first=f[0,l],front_last=f[0,h-1],frames=h-l,status='inspect_not_contact'))
        shared=np.isfinite(y[:,LEGS,0]).all(1)&np.isfinite(old['xyz'][:,LEGS,0]).all(1)
        stats.append(dict(take=n,frames=len(t),all_six=int(np.isfinite(y[:,LEGS,0]).all(1).sum()),stable=int(ok.sum()),common=int(shared.sum()),cv_old=length_cv(old['xyz'][shared]),cv_new=length_cv(y[shared]),ball_frames=int(hit.sum()),amp='hold'))
    tab(REPORT/'quality.csv',stats);tab(REPORT/'windows.csv',windows)
    if events:tab(TASK/'ball_windows.csv',events)
    print('totals',[(k,sum(x[k] for x in stats)) for k in ['frames','all_six','stable','common','ball_frames']],len(windows),len(set(x['take'] for x in windows)),len(events),len(set(x['take'] for x in events)))
    print('cv medians',*[np.nanmedian([z[k] for z in stats]) for k in ['cv_old','cv_new']]);print('longest',sorted(windows,key=lambda z:-z['frames'])[:3]);print('controls',stats[:2]);print('ball',[(x['take'],x['ball_frames']) for x in stats if x['ball_frames']])
if __name__=='__main__':main()
