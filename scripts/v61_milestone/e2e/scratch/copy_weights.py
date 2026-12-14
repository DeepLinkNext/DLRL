import hashlib
import json
import pathlib
import re
import shutil
import sys
import time
import urllib.request

root, dst = map(pathlib.Path,sys.argv[1:])
stage = root/'e2e'
proof = stage/'scratch-ready.json'
stop = time.monotonic()+2700
while not proof.is_file():
    if (root/'head.exit').is_file() or time.monotonic()>=stop:
        raise RuntimeError('Training checkpoint did not become available')
    time.sleep(5)
meta=json.loads(proof.read_text())
token=(stage/'transfer.key').read_text().strip()
dst.mkdir()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def copy(name, expected):
    assert re.fullmatch(r'[A-Za-z0-9_.-]+',name) and name not in ('.','..')
    target=dst/name
    tmp=target.with_suffix(target.suffix+'.part')
    for attempt in range(3):
        try:
            request=urllib.request.Request(f"http://{meta['ip']}:18964/{name}",
                headers={'Authorization':'Bearer '+token})
            with client.open(request,timeout=20) as source, tmp.open('wb') as out:
                shutil.copyfileobj(source,out,8*1024*1024)
            assert tmp.stat().st_size==expected['bytes']
            with tmp.open('rb') as out:
                assert hashlib.file_digest(out,'sha256').hexdigest()==expected['sha256']
            tmp.rename(target)
            print(name, expected['bytes'], flush=True)
            return
        except (OSError,ValueError):
            if attempt==2:
                raise
            time.sleep(4)

for name,expected in meta['files'].items():
    copy(name,expected)
receipt={'files':meta['files'],'target':str(dst)}
tmp=stage/'serve-copy.tmp'
tmp.write_text(json.dumps(receipt)+'\n')
tmp.rename(stage/'serve-copy.ok')
