import hashlib
import json
import pathlib
import sys

shared, source = map(pathlib.Path,sys.argv[1:3])
files={}
for file in sorted(source.iterdir()):
    if file.is_file():
        with file.open('rb') as stream:
            files[file.name]={'bytes':file.stat().st_size,'sha256':hashlib.file_digest(stream,'sha256').hexdigest()}
assert sum(name.endswith('.safetensors') for name in files)==3
pending=shared/'e2e/scratch-ready.tmp'
pending.write_text(json.dumps({'ip':sys.argv[3],'files':files})+'\n')
pending.rename(pending.with_suffix('.json'))
