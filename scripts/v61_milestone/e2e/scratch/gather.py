import json
import pathlib
import re
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

address, directory, token_path = sys.argv[1:]
root = pathlib.Path(directory)
token = pathlib.Path(token_path).read_text().strip()
pointer = root.parent.parent/'latest_checkpointed_iteration.txt'
ray.init(address=address)
nodes = [node for node in ray.nodes() if node['Alive']]
assert len(nodes) == 8

@ray.remote(num_cpus=0.1)
def inventory(directory):
    actor = pathlib.Path(directory)
    pointer = actor.parent.parent/'latest_checkpointed_iteration.txt'
    shards = {p.name:p.stat().st_size for p in actor.glob('model_world_size_64_rank_*.pt')}
    metadata = {'latest_checkpointed_iteration.txt':pointer.read_bytes()} if pointer.is_file() else {}
    for path in [actor/'fsdp_config.json', *sorted((actor/'huggingface').glob('*'))]:
        if path.is_file() and path.suffix not in ('.pt','.bin','.safetensors','.py'):
            assert path.stat().st_size <= 64*1024*1024
            metadata[str(path.relative_to(actor))] = path.read_bytes()
    return shards, metadata

options = [NodeAffinitySchedulingStrategy(node['NodeID'], soft=False) for node in nodes]
inventories = ray.get([inventory.options(scheduling_strategy=o).remote(directory) for o in options],timeout=120)
expected = {f'model_world_size_64_rank_{rank}.pt' for rank in range(64)}
available = [name for entries,_ in inventories for name in entries]
assert set(available) == expected and len(available) == 64, available
rank0 = next(n for n,(files,_) in enumerate(inventories) if 'model_world_size_64_rank_0.pt' in files)
metadata = inventories[rank0][1].copy()
for _,entries in inventories:
    for name,value in entries.items():
        metadata.setdefault(name,value)
for name in ('latest_checkpointed_iteration.txt','fsdp_config.json','huggingface/config.json'):
    assert name in metadata, ('missing checkpoint metadata',name,[list(files) for _,files in inventories])
assert metadata['latest_checkpointed_iteration.txt'].strip() == b'1'
for name,value in metadata.items():
    assert re.fullmatch(r'(?:huggingface/)?[A-Za-z0-9_.-]+',name)
    target = pointer if name==pointer.name else root/name
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(value)
    else:
        assert target.read_bytes()==value,name
print(json.dumps({'metadata_files':sorted(metadata),'rank0_node':nodes[rank0]['NodeManagerAddress']}),flush=True)

def copy_node(ip, entries):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name,size in entries.items():
        assert size>0
        path=root/name
        if path.exists():
            assert path.stat().st_size==size
            continue
        temp=path.with_suffix('.partial')
        for attempt in range(3):
            try:
                req=urllib.request.Request(f'http://{ip}:18964/{name}',headers={'Authorization':'Bearer '+token})
                with opener.open(req,timeout=45) as response,temp.open('wb') as out:
                    assert int(response.headers['Content-Length'])==size
                    shutil.copyfileobj(response,out,8*1024*1024)
                assert temp.stat().st_size==size
                temp.replace(path)
                print(f'{name} {size}',flush=True)
                break
            except OSError:
                if attempt==2: raise
with ThreadPoolExecutor(max_workers=8) as pool:
    futures=[pool.submit(copy_node,node['NodeManagerAddress'],entries) for node,(entries,_) in zip(nodes,inventories)]
    for future in futures: future.result()
print(json.dumps({'model_shards':len(available),'bytes':sum(sum(i.values()) for i,_ in inventories)}),flush=True)
ray.shutdown()
