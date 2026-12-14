import asyncio,hashlib,json,os,pathlib,sys,uuid
from aiohttp import web
from uenv.bridge.management_gateway import ManagementGatewayClient

root=pathlib.Path(__file__).parent
candidates=[]
template=json.loads((root/'template.json').read_text())
manager=ManagementGatewayClient(os.environ['UENV_PLATFORM_URL'],token_file=str(root/'token'))
semaphore=asyncio.Semaphore(4)

async def replay(i):
    async with semaphore:
        c=candidates[i]
        folder=root/f'candidate-{i:02}'
        folder.mkdir(exist_ok=True)
        patch=c['patch'] or ''
        assert not patch or hashlib.sha256(patch.encode()).hexdigest()==c['patch_sha256']
        async def complete(request):
            body=await request.json()
            (folder/'request.json').write_text(json.dumps(body))
            args={'message':patch}
            msg={'role':'assistant','content':patch,'tool_calls':[{'id':'call_replay','type':'function',
                     'function':{'name':'finish','arguments':json.dumps(args)}}]}
            return web.json_response({'id':'chatcmpl-replay','object':'chat.completion','model':body['model'],
                       'choices':[{'index':0,'message':msg,'finish_reason':'tool_calls'}],
                       'usage':{'prompt_tokens':1,'completion_tokens': max(1, len(patch.split())),
                                'total_tokens':1+max(1, len(patch.split()))}})
        app=web.Application()
        app.router.add_post('/v1/chat/completions',complete)
        runner=web.AppRunner(app)
        await runner.setup()
        try:
            site=web.TCPSite(runner,'127.0.0.1',0)
            await site.start()
            port=runner.addresses[0][1]
            cfg=json.loads(json.dumps(template))
            cfg['purpose']='evaluation'
            cfg.pop('training',None)
            cfg['agent']['config']={'system_prompt':'Replay an archived candidate patch for scorer comparison.', 'final_answer_tool':'finish'}
            cfg['tools']=[t for t in cfg['tools'] if t['name']=='finish']
            cfg['model'].update(endpoint=f'http://127.0.0.1:{port}/v1',model_id='frozen-pandas-patch-replay',source='simulated')
            cfg['model']['generation'].update(temperature=0,max_output_tokens=4096)
            cfg['limits'].update(max_generations=2,max_tool_calls=2,max_total_output_tokens=8192)
            (folder/'run.json').write_text(json.dumps(cfg))
            filename=folder/'run.log'
            with filename.open('wb') as log:
                proc=await asyncio.create_subprocess_exec(sys.executable,'-c',
                         'from uenv.bridge.commands import main; raise SystemExit(main())',
                         'run','--config',str(root/'client.yaml'),'--run',str(folder/'run.json'),
                         '--wait','--batch-size','1','--name',f'pandas-51605-{os.environ["DLRL_RUN_ID"]}-{i:02}',
                         '--id',uuid.uuid4().hex,'--output',str(folder/'result.jsonl'),stdout=log,stderr=log)
                rc=await proc.wait()
            rpath=folder/'result.jsonl'
            if rc or not rpath.is_file() or not rpath.stat().st_size:
                raise RuntimeError(f"UEnv run exited {rc}: {filename.read_text()[-1800:]}")
            r=json.loads(rpath.read_text())
            score=r.get('score') or {}
            ev=[json.loads(await asyncio.to_thread(manager.read_result_file,r,ref))
                for ref in score.get('evidence',[]) if ref['media_type']=='application/json']
            tests={k:v for row in ev for k,v in row.get('per_test',{}).items()}
            (folder/'score-evidence.json').write_text(json.dumps(ev))
            row=dict(index=i,uid=c['uid'],patch_sha256=c['patch_sha256'],independent_reward=c['reward'],
                     uenv_reward=score.get('reward'),score_status=score.get('status'),execution_status=r['execution_status'],
                     run_id=r['run_id'],test_count=len(tests),tests_passed=sum(v is True for v in tests.values()),
                     test_commands=sum('pytest' in str(x.get('argv',[])) for e in ev for x in e.get('commands',[])),
                     scorer_reasons=[e['reason'] for e in ev if 'reason' in e],
                     returned_patch_matches=patch.strip()==''.join(x.get('text','') for x in r.get('final_answer',[]) if isinstance(x,dict)).strip())
            (folder/'summary.json').write_text(json.dumps(row,indent=2))
            print(json.dumps(row),flush=True)
        finally:
            await runner.cleanup()

