import csv, pathlib, subprocess, tempfile, sys, unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
class TestDataBoundary(unittest.TestCase):
    def test_source_syntax(self):
        for folder in ('lib','tools','multicam','.'):
            for p in (ROOT/folder).glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);meta=root/'00_Metadata';meta.mkdir();(root/'01_Raw').mkdir();(root/'01_Raw/a.mp4').write_bytes(b'x')
            cmd=[sys.executable,'-B',str(ROOT/'pipeline.py'),'--data',tmp]
            for name,repeat,expected in [('01_Raw/a.mp4',1,True),('01_Raw/a.mp4',2,False),('01_Raw/../01_Raw/a.mp4',1,False)]:
                (meta/'manifest.csv').write_text('clip_id,take_id,rel_path,size_bytes\n'+f'001_cam01,001,{name},1\n'*repeat)
                self.assertEqual(subprocess.run(cmd+['audit'],capture_output=True).returncode==0,expected)
            self.assertNotEqual(subprocess.run(cmd+['side_fuse'],capture_output=True).returncode,0)
    def test_legacy_list(self):
        res=subprocess.run([sys.executable,'-B',str(ROOT/'motion.py'),'list'],capture_output=True)
        self.assertEqual(res.returncode,0,res.stderr);self.assertIn(b'k1-goalie-low-dive',res.stdout)
