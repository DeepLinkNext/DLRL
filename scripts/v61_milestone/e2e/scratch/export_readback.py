import hashlib
import json
import pathlib
import struct
import sys

root = pathlib.Path(sys.argv[1])
base, export, served = pathlib.Path('/shared/Intern-S2-Preview'), pathlib.Path(sys.argv[2])/'final', pathlib.Path(sys.argv[2])/'deeplinkengine-final'

def index(folder):
    return json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']

def tensor(folder, weights, name):
    with (folder/weights[name]).open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        metadata = json.loads(handle.read(length))[name]
        begin, end = metadata['data_offsets']
        handle.seek(8+length+begin)
        data = handle.read(end-begin)
        assert len(data) == end-begin
    return metadata['dtype'], metadata['shape'], hashlib.sha256(data).hexdigest()

index_base,index_export,index_served=map(index,(base,export,served))
rank0 = json.loads((root/'weight-probe/rank-0.json').read_text())
rows=[]
for sample in rank0['samples']:
    name=sample['tensor']
    original=tensor(base,index_base,name)
    trained=tensor(export,index_export,name)
    reloaded=tensor(served,index_served,name)
    assert original[:2] == trained[:2] == reloaded[:2]
    assert trained == reloaded
    rows.append(dict(tensor=name,shape=original[1],dtype=original[0],
                     initial_sha256=original[2],trained_sha256=trained[2],
                     served_sha256=reloaded[2],updated=original[2]!=trained[2]))
assert any(row['updated'] for row in rows)
result=dict(sampled_tensors=rows,checked=len(rows),changed=sum(row['updated'] for row in rows))
out=json.dumps(result,indent=2)+'\n'
(root/'e2e/export-readback.json').write_text(out)
print(out)
