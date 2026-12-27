"""Offline motion-reference orchestrator. Run under the isolated WSL interpreter."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUNTIME=Path.home()/'robot_motion_reference'

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def path(s, base=ROOT):
    s=str(s)
    if re.match(r'^[a-zA-Z]:[\\/]',s): s='/mnt/'+s[0].lower()+'/'+s[3:].replace('\\','/')
    p=Path(s).expanduser(); return (p if p.is_absolute() else base/p).resolve()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def launch(script,args,log,python=sys.executable,env=None, cwd=ROOT):
    proc=subprocess.run([python,'-B',str(ROOT/'lib'/script),*map(str,args)],cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    log.write_text(proc.stdout,encoding='utf-8'); print(proc.stdout,end=''); proc.check_returncode()
def main():
    p=argparse.ArgumentParser(description='Capture and retarget offline robot imitation references'); sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('list'); sub.add_parser('doctor')
    for cmd in ('run','smoke'):
        s=sub.add_parser(cmd); s.add_argument('task'); s.add_argument('--out'); s.add_argument('--preview',action='store_true'); s.add_argument('--verify',action='store_true'); s.add_argument('--consumer-root',default='~/supermimic_ws')
        if cmd=='run':
            s.add_argument('source'); s.add_argument('--kind',choices=['video','video-pose','body25'],required=True); s.add_argument('--source-fps',type=float); s.add_argument('--mpp',type=float); s.add_argument('--start',type=float,default=0); s.add_argument('--end',type=float); s.add_argument('--crop',type=int,nargs=4); s.add_argument('--visibility',type=float); s.add_argument('--provenance',required=True,help='Path to source/permission record, retained as a fingerprint')
    a=p.parse_args(); r=read(ROOT/'registry.json'); model=RUNTIME/'models/pose_landmarker_lite.task'
    if a.cmd=='list':
        for k,v in r['tasks'].items():
            t=read(path(v)); print(f'{k} | {t["robot"]} | {t["fps"]} Hz | {t["consumer"]}')
        return
    if a.cmd=='doctor':
        import mediapipe, mujoco, numpy, scipy
        assert Path(sys.prefix).resolve()==(RUNTIME/'.venv').resolve(), sys.prefix
        assert all(shutil.which(n) for n in ('ffmpeg','ffprobe'))
        assert digest(model)=='59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'
        for tid,f in r['tasks'].items():
            t=read(path(f)); rp=path(r['robots'][t['robot']]); prof=read(rp); m=mujoco.MjModel.from_xml_path(str(path(prof['xml'],rp.parent))); assert [m.joint(i).name for i in range(1,m.njnt)]==prof['joints']; print('PASS',tid,m.njnt-1,'hinge joints')
        print('PASS',sys.executable,'ffmpeg/ffprobe/model'); return
    if a.task not in r['tasks']: p.error('unknown task; use list')
    tp=path(r['tasks'][a.task]); task=read(tp); rp=path(r['robots'][task['robot']]); prof=read(rp); xml=path(prof['xml'],rp.parent)
    fixture=a.cmd=='smoke'; cfg=task.get('fixture')
    if fixture and not cfg: p.error('no fixture registered for task')
    inp=path(cfg['input'] if fixture else a.source); kind=cfg['source_kind'] if fixture else a.kind; source_fps=cfg.get('source_fps') if fixture else a.source_fps
    if not fixture:
        pp=path(a.provenance); assert pp.is_file() and pp.stat().st_size,'source/permission record required'
        if kind in ('video','video-pose') and not (a.mpp and a.mpp>0):p.error('provide measured --mpp for video or video-pose')
        if kind=='body25' and not (source_fps and source_fps>0):p.error('provide positive --source-fps')
    assert inp.is_file() and xml.is_file(), (inp,xml)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out=path(a.out or ROOT/'runs'/a.task/stamp)
    out.mkdir(parents=True,exist_ok=False); data=out/'reference'; manifest=out/'run.json'
    def save(): manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    meta=dict(status='in_progress',task=a.task,robot=task['robot'],fixture=fixture,input=str(inp),sha256=digest(inp),source_kind=kind,profile_sha256=digest(rp),task_sha256=digest(tp),xml_sha256=digest(xml),cli=sys.argv[1:],stages={})
    if not fixture:meta['provenance']={'path':str(pp),'sha256':digest(pp)}
    save()
    try:
        if kind=='video':
            meta['stage']='extract'; save(); ext=[inp,out/'human','--model',model,'--start',a.start]; ext+=['--end',a.end] if a.end is not None else []; ext+=['--crop',*a.crop] if a.crop else []
            launch('extract.py',ext,out/'extract.log'); inp=out/'human/human_pose.npz'; kind='video-pose'; meta['stages']['extract']='pass'
        meta['stage']='retarget'; save(); args=[inp,data,'--profile',rp,'--task',tp,'--source-kind',kind]
        if kind=='video-pose':args+=['--mpp',a.mpp];args+=['--visibility',a.visibility] if a.visibility is not None else []
        if kind=='body25':args+=['--source-fps',source_fps]
        launch('retarget.py',args,out/'retarget.log'); files=sorted(data.glob('candidate_*.npz')); assert len(files)==(2 if task['mirror'] else 1)
        qc=read(data/'qc.json'); assert not fixture or qc['frames']==cfg['expected_frames']; meta['stages']['retarget']='pass'; meta['files']={x.name:digest(x) for x in files}
        if a.preview:
            meta['stage']='preview'; save(); env={**os.environ,'MUJOCO_GL':'egl','LD_LIBRARY_PATH':'/usr/lib/wsl/lib'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')}; launch('preview.py',[data,'--xml',xml],out/'preview.log',env=env); meta['stages']['preview']='pass'
        if a.verify:
            meta['stage']='verify'; save(); assert task['consumer']=='mjlab-research','unregistered consumer adapter'; c=path(a.consumer_root); env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':':'.join(str(c/'third_party'/x/'src') for x in ('mjlab_research','supermimic'))}
            launch('verify_loader.py',[xml,rp,task['fps'],*files],out/'loader.log',python=str(c/'.venv/bin/python'),env=env,cwd=RUNTIME); meta['stages']['verify']='pass'
        meta['status']='candidate_only'; meta['landing_review']=task['landing_review']; meta.pop('stage',None); save(); print('CANDIDATE ONLY:',out)
    except BaseException as ex:
        meta['status']='failed'; meta['error']=str(ex); save(); raise

if __name__=='__main__':main()
