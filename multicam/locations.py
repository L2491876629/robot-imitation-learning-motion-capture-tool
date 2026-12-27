import os
from pathlib import Path
if not __debug__: raise RuntimeError('Do not disable validation with -O')
def data_root():
    if not os.getenv('MOTION_DATA_ROOT'): raise SystemExit('Run pipeline.py --data <database> <stage>')
    root=Path(os.environ['MOTION_DATA_ROOT']).expanduser().resolve(strict=True)
    if not (root/'00_Metadata').is_dir():raise ValueError('Expected database root, not a video directory')
    return root
