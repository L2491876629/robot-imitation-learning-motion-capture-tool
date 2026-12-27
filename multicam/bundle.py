"""Internal handoff: copy only approved categories of existing video derivatives, never transcode."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, shutil, sys, zipfile
from locations import data_root

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    root=data_root(); dest=Path(sys.argv[1]).resolve(); archive=dest.with_name(dest.name+'.zip')
    assert not dest.is_relative_to(root) and not dest.is_relative_to(Path(__file__).resolve().parents[1])
    if dest.exists() or archive.exists():raise FileExistsError(dest)
    def rows(path):
        with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    def table(name,records):
        with (dest/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
    cats=('点球','带球射门');selected=[r for r in rows('00_Metadata/manifest.csv') if r['category_dir'] in cats]
    raw={r['clip_id']:r for r in selected};jobs=[r for r in rows('01_Aligned/export.csv') if r['clip'] in raw];takes={r['take_id'] for r in selected}
    assert len(selected)==len(raw)==len(jobs)==185 and set(raw)=={r['clip'] for r in jobs}
    assert all({r['camera_id'] for r in selected if r['take_id']==n}=={'01','02','03','04','05'} for n in takes)
    assert {r['clip'][:3] for r in jobs if r['status']=='review'}=={'163'}
    assert all(r['status'] in ('candidate','review') for r in jobs)
    assert shutil.disk_usage(dest.parent).free>2.2*sum(int(r['bytes']) for r in jobs)
    dest.mkdir();records=[]
    for r in sorted(jobs,key=lambda x:x['clip']):
        x=raw[r['clip']];src=(root/r['path']).resolve(strict=True);assert src.is_relative_to(root/'01_Aligned') and src.parts[-3]==x['category_dir'] and src.stem==x['camera_id'] and src.suffix=='.mp4' and x['sha256']==r['source_hash']
        target=dest.joinpath(*src.parts[-3:]);assert not target.exists();target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,target);assert sha(target)==r['output_hash']==sha(src)
        records.append({**r,'path':target.relative_to(dest).as_posix()})
    table('videos.csv',records);w=[r for r in rows('06_QualityControl/reports/1220_v1/windows.csv') if r['take'] in takes];assert len(w)==len(takes)==37 and {r['take'] for r in w}==takes
    table('windows.csv',w);rawdir=root/'01_Raw/videos/20261220_门将训练';cal=root/'00_Metadata/calibration/20261220_v1';info=dest/'相机';info.mkdir()
    for src in (rawdir/'机位分布说明.md',rawdir/'机位分布示意图_俯视修正版.png',cal/'内参核对.md'):shutil.copyfile(src,info/src.name)
    params=json.loads((cal/'intrinsics.json').read_text(encoding='utf-8-sig'));params.pop('source_zip_sha256',None)
    for c,v in params['cameras'].items():v.pop('source',None);v.pop('source_note',None)
    (info/'intrinsics.json').write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding='utf8')
    note=info/'内参核对.md';note.write_text(note.read_text(encoding='utf-8-sig').replace('原包相机内参数据.zip 已留存，','原始交付包不随附，').replace('用户确认 `03机位/04内参.txt` 仅文件名误写，参数归属 03，不属于 04。','编号已核实。'),encoding='utf8')
    (dest/'README.md').write_text('''# 队内试验｜已裁时间窗版本

点球 24 组、带球射门 13 组，每组 01–05 五路。文件为既有对齐版的原字节副本，保留音轨、1080p 和各自帧率；不是未剪母片。先按 [索引](videos.csv) 选 candidate 试验，163 为 review，单独复核后再用。仅限获准队员内部研究，不公开上传；视频含人像和声音，训练及再分发前另核许可。

1. 看 [机位说明](相机/机位分布说明.md) 和 [修正版图](相机/机位分布示意图_俯视修正版.png)。面向球门从左到右 02、01、03，编号不用换。优先检查 02 与 04/05，不用相向两侧单独测深。
2. [参数](相机/intrinsics.json) 和 [使用限制](相机/内参核对.md)：按 K_1920x1080 和 dist_order 使用。01 仅回看；03 主点异常暂停；04 已换算，别再减半；05 边缘需核。4 号球，门框尺寸待测。没有已验证的现场外参或三维真值，勿把镜头坐标直接当世界到相机平移向量。
3. 三路先按各自播放时间读帧，不按相同帧号。04 120 fps，其他约 60。精细比较时用共同秒数 = 当前视频 PTS + round_ms/1000；[原时间窗](windows.csv) 只用于追溯，不能再裁一次。fit_max_ms 为声音内部一致性，audio_delta_ms 为音画时长差，均不等于实际同步精度。请逐帧检查共同事件、脚球遮挡与恢复，返回异常组号、机位、帧和第三视角误差。
4. SHA256SUMS.txt 使用包内相对路径。source_hash 指未随包提供的源切片；output_hash 才是本包视频哈希。解压到短路径，使用支持中文和 ZIP64 的工具。
''',encoding='utf8')
    files=sorted(p for p in dest.rglob('*') if p.is_file());checks={p.relative_to(dest).as_posix():sha(p) for p in files};cs=dest/'SHA256SUMS.txt';cs.write_text(''.join(f'{v}  {k}\n' for k,v in checks.items()),encoding='utf8');checks[cs.name]=sha(cs)
    tmp=archive.with_suffix('.partial');
    with zipfile.ZipFile(tmp,'x',allowZip64=True) as z:
        for k in checks:z.write(dest/k,dest.name+'/'+k,compress_type=zipfile.ZIP_STORED if k.endswith('.mp4') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist())==len(checks)
        for k,h in checks.items():
            with z.open(dest.name+'/'+k) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    tmp.rename(archive);print(archive,archive.stat().st_size,len(checks),Counter(x['category_dir'] for x in selected),Counter(x['status'] for x in records),sha(archive))
if __name__=='__main__':main()
