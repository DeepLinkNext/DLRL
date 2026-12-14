import collections
import json
import os
import shutil
from pathlib import Path

base = Path('/shared/Intern-S2-Preview')
trained = Path('/work/train/final')
dest = trained.parent / 'deeplinkengine-final'
stage = dest.with_name(dest.name + '.staged')
assert not dest.exists()
stage.mkdir()

def inspect(root):
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    tensors = {}
    for shard in sorted(set(index.values())):
        path = root / shard
        with path.open('rb') as fh:
            size = int.from_bytes(fh.read(8), 'little')
            assert 0 < size < 20_000_000
            header = json.loads(fh.read(size))
        for name, info in header.items():
            if name != '__metadata__':
                assert index[name] == shard and name not in tensors
                start, end = info['data_offsets']
                assert 0 <= start <= end <= path.stat().st_size - 8 - size
                tensors[name] = (path, start + 8 + size, end - start, info)
    assert tensors.keys() == index.keys()
    return tensors

def qualified_name(key):
    for tower in ('visual', 'time_series'):
        prefix = f'model.language_model.{tower}.'
        if key.startswith(prefix):
            return f'model.{tower}.' + key[len(prefix):]
    return key

before, checkpoint = inspect(base), inspect(trained)
after = {qualified_name(k): v for k, v in checkpoint.items()}
assert len(after) == len(checkpoint) == 1313
assert after.keys() <= before.keys()
missing = before.keys() - after.keys()
assert len(missing) == 785 and all(name.startswith('mtp.') for name in missing)
assert all(before[k][3]['shape'] == v[3]['shape'] for k, v in after.items())
dtype_deltas = {k: [before[k][3]['dtype'], v[3]['dtype']] for k, v in after.items() if v[3]['dtype'] != before[k][3]['dtype']}
assert dtype_deltas == {'model.time_series.encoder_embed.pos_encoder.pe': ['F32','BF16'], 'lm_head.weight':['F32','BF16']}

def write_shard(filename, rows):
    head = {'__metadata__': {'format': 'pt'}}
    offset = 0
    for key, (_, start, size, info) in rows:
        head[key] = {**info, 'data_offsets':[offset, offset + size]}
        offset += size
    encoded = json.dumps(head, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    sources = {}
    try:
        with (stage / filename).open('wb', buffering=0) as out:
            out.write(len(encoded).to_bytes(8,'little'))
            out.write(encoded)
            for _, (src, start, remain, _) in rows:
                if src not in sources:
                    sources[src] = src.open('rb', buffering=0)
                stream = sources[src]
                stream.seek(start)
                while remain:
                    chunk = stream.read(min(remain, 32 * 1024 * 1024))
                    assert chunk
                    out.write(chunk)
                    remain -= len(chunk)
        assert (stage / filename).stat().st_size == 8 + len(encoded) + offset
    finally:
        for stream in sources.values(): stream.close()
    print(f'{filename}: {len(rows)} tensors, {offset} bytes', flush=True)
    return offset

groups = collections.defaultdict(list)
for key, row in after.items(): groups[row[0].name].append((key, row))
for key in sorted(missing): groups['original-mtp.safetensors'].append((key, before[key]))
weight_map = {}
total_size = 0
for i, (original_shard, rows) in enumerate(sorted(groups.items()), 1):
    name = f'model-{i:05d}-of-{len(groups):05d}.safetensors'
    rows.sort(key=lambda v:(str(v[1][0]), v[1][1]))
    total_size += write_shard(name, rows)
    weight_map.update({key:name for key, _ in rows})

for src in base.iterdir():
    if src.is_file() and not src.name.endswith('.safetensors') and src.name != 'model.safetensors.index.json':
        (stage / src.name).symlink_to(src)
(stage / 'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total_size},'weight_map':weight_map}))
validated = inspect(stage)
assert len(validated) == 2098 and validated.keys() == before.keys()
assert all(validated[k][3]['shape'] == before[k][3]['shape'] for k in validated)
(stage / 'dlrl_weight_mapping.json').write_text(json.dumps({
    'trained_tensors':len(after),'renamed_tensors':sum(qualified_name(k)!=k for k in checkpoint),
    'original_mtp_tensors':len(missing),'dtype_deltas':dtype_deltas,'total_bytes':total_size
},indent=2))
stage.rename(dest)
print(dest)
