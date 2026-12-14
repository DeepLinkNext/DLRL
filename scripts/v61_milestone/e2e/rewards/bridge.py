import asyncio, hashlib, json, pathlib, re, shutil, sys, time

import replay

work=pathlib.Path(sys.argv[1])
run_root=pathlib.Path(sys.argv[2])
exchange=run_root/'exchange'
scoring_archive=run_root/'dlenv-scoring'
log=work/'bridge-events.jsonl'
case='pandas-dev__pandas-51605'

def record(row):
    with log.open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def write_result(path,row):
    tmp=path.with_suffix('.response-tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(path)

async def grade(source):
    payload=json.loads(source.read_text())
    assert set(payload)=={'case','patch'} and payload['case']==case
    patch=payload['patch']
    digest=hashlib.sha256(patch.encode()).hexdigest()
    index=len(replay.candidates)
    replay.candidates.append(dict(uid=source.stem,patch=patch,patch_sha256=digest,reward=None))
    try:
        await asyncio.wait_for(replay.replay(index),timeout=590)
        folder=work/f'candidate-{index:02}'
        result=json.loads((folder/'summary.json').read_text())
        evidence=json.loads((folder/'score-evidence.json').read_text())
        assert result['execution_status']=='completed' and result['score_status']=='ok' and result['returned_patch_matches'],result
        assert type(result['uenv_reward']) is int and result['uenv_reward'] in (0,1),result
        tests=[cmd for row in evidence for cmd in row.get('commands',[]) if 'pytest' in str(cmd.get('argv',[]))]
        if tests:
            assert len(tests)==1
            if tests[0]['exit_code'] not in (0,1):
                stderr=tests[0].get('stderr','')
                changed=set(re.findall(r'^\+\+\+ b/([^\r\n]+)',patch,flags=re.M))
                syntax_files=set(re.findall(r'File "/workspace/repo/([^"]+)"',stderr))
                patch_syntax_error=(tests[0]['exit_code']==4 and result['uenv_reward']==0 and
                    re.search(r'\b(?:SyntaxError|IndentationError|TabError):',stderr) and
                    bool(changed & syntax_files))
                if not patch_syntax_error:
                    issue=stderr[-600:]
                    raise RuntimeError(f'UEnv pytest aborted before a valid score, exit={tests[0]["exit_code"]}: {issue}')
                result['scorer_reasons'].append('candidate_syntax_error')
                (folder/'summary.json').write_text(json.dumps(result,indent=2))
        else:
            assert result['uenv_reward']==0 and 'candidate_patch_rejected' in result['scorer_reasons'],result
        out={'score':result['uenv_reward'],'uenv_run_id':result['run_id'],
             'tests_passed':result['tests_passed'],'tests_total':result['test_count'],
             'reason':','.join(result['scorer_reasons'])}
        record({'request':source.stem,'candidate':index,'patch_sha256':digest,**out})
        scoring_archive.mkdir(parents=True,exist_ok=True)
        target=scoring_archive/f'candidate-{index:02}'
        target.mkdir(exist_ok=True)
        for file in ('summary.json','result.jsonl','score-evidence.json'):
            shutil.copy2(folder/file,target/file)
    except Exception as error:
        out={'error':str(error) or type(error).__name__}
        record({'request':source.stem,'candidate':index,**out})
    write_result(source.with_suffix('.result'),out)

async def main():
    replay.semaphore=asyncio.Semaphore(6)
    outstanding={}
    idle_until=time.monotonic()+7200
    while (time.monotonic()<idle_until and not (run_root/'head.exit').is_file()) or outstanding:
        if exchange.is_dir():
            for f in sorted(exchange.glob('*.request')):
                if (re.fullmatch(r'[0-9a-f]{32}',f.stem) and not f.with_suffix('.result').exists()
                    and f.stem not in outstanding):
                    outstanding[f.stem]=asyncio.create_task(grade(f))
        for name,task in list(outstanding.items()):
            if task.done():
                await task
                del outstanding[name]
        await asyncio.sleep(2)
    if scoring_archive.is_dir() and log.is_file():
        shutil.copy2(log,scoring_archive/log.name)

asyncio.run(main())
