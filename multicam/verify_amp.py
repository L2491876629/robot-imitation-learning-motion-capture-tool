"""Read-only test against the installed AMP file loader; CSV is temporary."""
from pathlib import Path
import csv, tempfile, json
import numpy as np
from scipy.spatial.transform import Rotation
from booster_mjlab.motion.motion_data import MotionFile, BOOSTER_K1_CSV_HEADER
from locations import data_root

root=data_root();tag='side_066_106_v2';report=root/'06_QualityControl/reports'/tag
records=list(csv.DictReader((report/'k1_qc.csv').open(encoding='utf-8-sig')));assert len({r['key'] for r in records})==len(records)>0
profile=json.loads((Path(__file__).resolve().parents[1]/'profiles/booster-k1.json').read_text())
def canon(n):return n.removeprefix('aa').removesuffix('_joint').lower()
assert [canon(n) for n in profile['joints']]==[n.removesuffix('_dof').lower() for n in BOOSTER_K1_CSV_HEADER[7:]]
rows=[]
with tempfile.TemporaryDirectory() as tmp:
    for r in records:
        p=root/'04_Retargeted/Booster_K1'/tag/'HOLD'/(r['key']+'.npz');a=np.load(p);assert a['joints'].tolist()==profile['joints'] and int(a['fps'])==30 and a['status']=='hold'
        q=a['q'];rot=Rotation.from_quat(a['wxyz'][:,[1,2,3,0]]);path=Path(tmp)/'test.csv'
        np.savetxt(path,np.c_[np.arange(len(q)),a['root']*100,rot.as_euler('xyz',degrees=True),np.rad2deg(q)],delimiter=',',header=','.join(BOOSTER_K1_CSV_HEADER),comments='',fmt='%.9f')
        m=MotionFile.load(path);err=max(np.max(abs(m.dof_pos-q)),np.max(abs(m.root_pos-a['root'])),np.max((Rotation.from_quat(m.root_rot)*rot.inv()).magnitude()))
        assert m.num_frames==len(q)==int(r['frames']) and m.fps==30 and err<1e-5
        rows.append([r['key'],len(q),float(err),'file_roundtrip_only','hold'])
with (report/'amp_roundtrip.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['key','frames','max_error_m_or_rad','test','amp']);w.writerows(rows)
print('MotionFile PASS',len(rows),sum(x[1] for x in rows),max(x[2] for x in rows))
