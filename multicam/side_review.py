from side_fuse import *
from scipy.ndimage import median_filter
EDGES=[(11,12),(23,24),(11,23),(12,24),(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(27,29),(29,31),(27,31),(24,26),(26,28),(28,30),(30,32),(28,32)]
def synthetic_check():
 X=np.array([[[.2,.7,.15],[-.2,.3,1.14],[.1,.5,.97]]]);p=np.stack([cv.projectPoints(((X-C[i])@base[i].T).reshape(-1,3),np.zeros(3),np.zeros(3),K[i],D[i])[0].reshape(1,-1,2) for i in range(3)]);m=np.ones(p.shape[:-1],bool);rec=tri(p,m,base)[0];assert np.max(abs(rec-X))<.001;m[0]=False;assert np.isnan(tri(p,m,base)[0]).all();print('synthetic only: triangulation + no front PASS')
def review(n):
 assert n in TAKES
 with np.load(H/'diagnostic3d'/(n+'.npz')) as f:
  t=f['time'];idx=f['frame_index'];xy=f['xy'];v=f['valid'];xyz=f['xyz'];assert np.array_equal(np.isfinite(xyz).all(-1),f['side']>0);assert np.max(abs(f['observed_time']-t))<.009
 with np.load(B/'tracks2d'/(n+'.npz')) as f:tr=f['xyrs'];assert np.array_equal(f['time'],t)
 N=len(t);assert np.all(np.diff(t)>0);caps=[cv.VideoCapture(str(path(n,c))) for c in CAMS];now=[-1]*3;target=V/(n+'.mp4');tmp=target.with_suffix('.tmp.mp4');proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x300','-framerate','30','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
 for k in range(0,N,2):
  im=np.zeros((300,1440,3),np.uint8)
  for j,c in enumerate(CAMS):
   cap=caps[j]
   while now[j]<idx[j,k]:assert cap.grab();now[j]+=1
   ok,a=cap.retrieve();assert ok;a=cv.resize(a,(480,270),interpolation=cv.INTER_AREA)
   for l,h in EDGES:
    if v[j,k,l] and v[j,k,h]:cv.line(a,tuple(np.rint(xy[j,k,l]/4).astype(int)),tuple(np.rint(xy[j,k,h]/4).astype(int)),(74,241,100) if l%2 else (245,184,55),2,cv.LINE_AA)
   for h in [11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32]:
    if v[j,k,h]:cv.circle(a,tuple(np.rint(xy[j,k,h]/4).astype(int)),3,(235,255,255),-1)
   x,y,r,s=tr[j,k];
   if np.isfinite(x):cv.circle(a,(round(x/4),round(y/4)),round(r/4)+3,(0,195,255),2)
   im[30:,j*480:(j+1)*480]=a;cv.putText(im,f'{n}  CAM{c}  {t[k]:.3f}s  F{now[j]}  2D / REVIEW',(480*j+8,21),cv.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv.LINE_AA)
  proc.stdin.write(im.tobytes())
  if k==2*(N//4):cv.imwrite(str(V/(n+'.jpg')),im)
 proc.stdin.close();assert proc.wait()==0
 for cap in caps:cap.release()
 check=cv.VideoCapture(str(tmp));m=0
 while check.read()[0]:m+=1
 check.release();assert m==(N+1)//2;tmp.replace(target);return n,m
if __name__=='__main__':
 synthetic_check();V.mkdir(parents=True,exist_ok=True)
 with ProcessPoolExecutor(3) as pool:
  print(list(pool.map(review,sys.argv[1:] or TAKES)))