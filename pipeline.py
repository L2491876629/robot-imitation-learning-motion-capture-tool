"""Process a separate offline dataset; never launch training."""
import argparse, os, subprocess, sys, json, csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = 'build_manifest qc_sync align_windows export_windows side_capture side_fuse side_evaluate side_review side_check refine k1_probe verify_amp bundle'.split()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--write-v1', action='store_true', help='Allow regeneration of legacy derived files')
    parser.add_argument('stage', choices=['audit', *STAGES])
    parser.add_argument('options', nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if not __debug__: parser.error('Python -O is unsupported')
    root = a.data.expanduser().resolve(strict=True)
    if not (root/'00_Metadata').is_dir() or root.is_relative_to(HERE): parser.error('Use an independent data root with 00_Metadata')
    if a.stage in ['qc_sync','align_windows','export_windows','side_fuse','side_review','side_evaluate'] and not a.write_v1:
        parser.error('Legacy output protected. Back up and explicitly specify --write-v1 before the stage.')
    if a.stage == 'audit':
        with (root/'00_Metadata/manifest.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        assert rows and len({x['clip_id'] for x in rows})==len(rows)
        assert len({x['rel_path'] for x in rows})==len(rows)
        for x in rows:
            p=Path(x['rel_path']); assert not p.is_absolute() and '..' not in p.parts and p.parts[0]=='01_Raw'
            assert (root/p).stat().st_size==int(x['size_bytes']), p
        print(json.dumps(dict(clips=len(rows),takes=len({x['take_id'] for x in rows}),size_check='ok')));return
    env=dict(os.environ,MOTION_DATA_ROOT=str(root),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B',str(HERE/'multicam'/(a.stage+'.py')),*a.options],check=True,env=env)

if __name__=='__main__':main()
