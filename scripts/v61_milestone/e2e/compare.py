import json, pathlib, sys

root=pathlib.Path(sys.argv[1])
folders={phase:root/name for phase,name in [('initial','initial'),('trained','trained')]}
def read(folder, name): return json.loads((folder/name).read_text())
configs=[read(folder,'config.json') for folder in folders.values()]
assert configs[0]['model']['endpoint'] != configs[1]['model']['endpoint']
for x in configs:
    x['model'].pop('endpoint')
    assert x['limits']['max_generations']==x['limits']['max_tool_calls']==24
    assert x['limits']['max_total_output_tokens']==16384
    assert x['model']['generation']['max_output_tokens']==8192
    assert x['model']['generation']['temperature']==0
assert configs[0] == configs[1]
comparison={}
for phase,folder in folders.items():
    summary=read(folder,'summary.json')
    parsed=read(folder,'score.json')
    tests={k:v for row in parsed for k,v in row.get('per_test',{}).items()}
    events=read(folder,'trajectory.json')['events']
    requests=list(folder.glob('request-*.json'))
    assert summary['execution_status']=='completed' and summary['score_status']=='ok' and len(tests)==15
    assert len(requests)==summary['usage']['generation_count']
    assert all(read(folder,f.name)['body']['chat_template_kwargs']['enable_thinking'] is False for f in requests)
    assert summary['thinking_chars']==0
    outputs=[str(e['payload']) for e in events if e['kind']=='tool_result']
    assert any('UEnv testbed ready' in s and '/opt/miniconda3/envs/testbed/bin/python' in s for s in outputs)
    commands=[t.get('arguments',{}).get('command','') for e in events if e['kind']=='generation'
                          for t in e['payload'].get('tool_calls',[])]
    comparison[phase]={**summary,'per_test':tests,'package_install_commands':sum('pip install' in c for c in commands),
                       'testbed_import_verified':True,
                       'remote_requests_with_thinking_off':len(requests)}
    print(phase,{k:v for k,v in comparison[phase].items() if k in ('run_id','passed','total','usage','reward','termination_reason','package_install_commands')})
assert comparison['initial']['per_test'].keys()==comparison['trained']['per_test'].keys()
comparison['delta_passed']=comparison['trained']['passed']-comparison['initial']['passed']
comparison['config']=configs[0]
(root/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
