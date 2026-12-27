# -*- coding: utf-8 -*-
import os, json, subprocess, hashlib, csv
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

from locations import data_root
ROOT = str(data_root())
RAW  = os.path.join(ROOT, "01_Raw", "videos", "20261220_门将训练")
OUT  = os.path.join(ROOT, "00_Metadata", "manifest.new.csv")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def probe(p):
    j = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,sample_rate,channels:format=duration,size",
        "-of","json",p], text=True))
    v = [s for s in j["streams"] if s["codec_type"]=="video"][0]
    a = [s for s in j["streams"] if s["codec_type"]=="audio"]
    return dict(width=v["width"], height=v["height"], fps=v["avg_frame_rate"], r_fps=v["r_frame_rate"],
                codec=v["codec_name"], nb_frames=int(v.get("nb_frames") or 0),
                duration_s=round(float(j["format"]["duration"]),3),
                audio_codec=(a[0]["codec_name"] if a else ""),
                audio_sr=(int(a[0]["sample_rate"]) if a else 0),
                audio_ch=(int(a[0]["channels"]) if a else 0))

rows = []
clip_meta = []
for cat in sorted(os.listdir(RAW)):
    cp = os.path.join(RAW, cat)
    if not os.path.isdir(cp): continue
    for act in sorted(os.listdir(cp)):
        ap = os.path.join(cp, act)
        if not os.path.isdir(ap): continue
        no = act.split("_")[0]
        name = act.split("_")[1] if "_" in act else act
        nth = act.rsplit("_第",1)[1].rstrip("次") if "_第" in act else ""
        for fn in sorted(os.listdir(ap)):
            if not fn.endswith(".mp4"): continue
            cam = fn.split(".")[0]
            p = os.path.join(ap, fn)
            rows.append(dict(clip_id=f"{no}_cam{cam}", take_id=no, action_no=no, action_name=name, attempt_no=nth,
                             category_dir=cat, camera_id=cam,
                             rel_path=os.path.relpath(p, ROOT).replace("\\","/"), path=p))
            clip_meta.append(rows[-1])

def work(r):
    r.update(probe(r["path"]))
    r["sha256"] = sha256(r["path"])
    r["size_bytes"] = os.path.getsize(r["path"])
    r["calibration_id"] = "TODO"
    r["sync_error_ms"] = "TODO"
    r["consent_ref"] = "TODO"
    r["train_allowed"] = "TODO"
    del r["path"]
    return r

with ThreadPoolExecutor(12) as ex:
    rows = list(ex.map(work, rows))

cols = ["clip_id","take_id","action_no","action_name","attempt_no","category_dir","camera_id",
        "rel_path","codec","width","height","fps","nb_frames","duration_s","size_bytes",
        "audio_codec","audio_sr","audio_ch","sha256","calibration_id","sync_error_ms","consent_ref","train_allowed"]
with open(OUT, "x", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({k:r.get(k,"") for k in cols})

# 汇总
by_take = defaultdict(list)
for r in rows: by_take[r["take_id"]].append(r)
span = [(t, max(x["duration_s"] for x in g) - min(x["duration_s"] for x in g)) for t,g in by_take.items()]
span.sort(key=lambda x:-x[1])
print("rows:", len(rows))
print("takes:", len(by_take), "rows/take:", set(len(v) for v in by_take.values()))
print("top 10 机位间时长差(s):", [(t, round(s,2)) for t,s in span[:10]])
print("时长差>0.5s 的 take 数:", sum(1 for _,s in span if s>0.5))
print("total GB:", round(sum(r["size_bytes"] for r in rows)/2**30,2))
print("fps 分布:", sorted(set(r["fps"] for r in rows)))