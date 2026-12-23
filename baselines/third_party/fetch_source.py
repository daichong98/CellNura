#!/usr/bin/env python3
"""Download the pinned TSFD source without datasets, weights or environments."""
import argparse,hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
SOURCE_DIR = Path(__file__).resolve().parent
TSFD_URL = "https://github.com/Mr-TalhaIlyas/TSFD"
TSFD_COMMIT = "7620aaf02b9367f898a8d8f1a097fa508e0c55d4"

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name',choices=['tsfd'])
    ap.add_argument('--destination',type=Path,default=SOURCE_DIR/'tsfd')
    a=ap.parse_args(argv)
    dest=a.destination.expanduser().resolve()
    if dest.exists():raise FileExistsError(f'Destination exists; refusing to overwrite source: {dest}')
    with tempfile.TemporaryDirectory(prefix='cellnura-source-') as tmp:
        repository=Path(tmp)/'repository'
        subprocess.run(['git','clone','--no-checkout',TSFD_URL,str(repository)],check=True)
        subprocess.run(['git','-C',str(repository),'checkout','--detach',TSFD_COMMIT],check=True)
        commit=subprocess.check_output(['git','-C',str(repository),'rev-parse','HEAD'],text=True).strip()
        if commit!=TSFD_COMMIT:raise ValueError('Fetched commit does not match pinned source')
        dest.mkdir(parents=True,exist_ok=False);files={}
        for directory,dirs,names in os.walk(repository):
            dirs[:]=[d for d in dirs if d not in {'.git','__pycache__','weights','data','datasets','results','logs','wandb'}]
            for name in names:
                path=Path(directory)/name
                if path.suffix.lower() not in {'.py','.txt','.md','.json','.yaml','.yml','.toml','.cfg'} and name not in {'LICENSE','LICENSE.txt','COPYING','NOTICE'}:continue
                target=dest/path.relative_to(repository);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
                files[str(target.relative_to(dest))]=hashlib.sha256(target.read_bytes()).hexdigest()
        missing=[f for f in ['scripts/models.py','scripts/bifpn.py','scripts/losses.py','slide_inference/utils.py'] if not(dest/f).is_file()]
        if missing:raise ValueError('Pinned repository has missing required source: '+str(missing))
        licenses=[f for f in files if Path(f).name in {'LICENSE','LICENSE.txt','COPYING'}]
        (dest/'FETCH_MANIFEST.json').write_text(json.dumps({'upstream_url':TSFD_URL,'commit':commit,'files':files,'license_files':licenses,'license_note':'No license found at collected commit; consult authors for redistribution permissions' if not licenses else 'Original upstream license files preserved'},indent=2))
    print(json.dumps({'fetched':True,'commit':commit,'files':len(files),'destination':str(dest),'weights_downloaded':False}))
    return 0
if __name__=='__main__':raise SystemExit(main())
