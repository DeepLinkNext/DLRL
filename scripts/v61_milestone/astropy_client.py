import asyncio
import json
import pathlib
import sys
import traceback
import uuid
from uenv.bridge.model_sessions import OutboundModelSession
from uenv.bridge.commands import main
from uenv.bridge.client_settings import load_client_settings
from uenv.bridge.management_gateway import ManagementGatewayClient

_, _, directory, profile, run_name = sys.argv
root = pathlib.Path(directory).resolve()
counter = 0
activation = 'source /opt/miniconda3/bin/activate testbed >/dev/null && '
preflight = '''/opt/miniconda3/envs/testbed/bin/python -c "import erfa, numpy, pytest; import astropy.modeling; print('UEnv testbed ready')" && '''

async def respond(self, frame):
    global counter
    counter += 1
    index = counter
    body = frame['payload']
    body['chat_template_kwargs'] = {**(body.get('chat_template_kwargs') or {}), 'enable_thinking': False}
    (root / f'request-{index:02}.json').write_text(json.dumps({'generation_id': frame['generation_id'], 'body': body}))
    print(json.dumps({'captured': index, 'max_tokens':body.get('max_tokens'), 'chat_template_kwargs':body['chat_template_kwargs']}), flush=True)
    try:
        headers = {**self.headers, 'X-UEnv-Generation-ID': frame['generation_id']}
        async with self.client.post(self.endpoint + '/chat/completions', json=body,
              headers=headers, allow_redirects=False) as response:
            raw = bytearray()
            async for chunk in response.content.iter_chunked(64*1024):
                raw.extend(chunk)
                if len(raw) > 8*1024*1024:
                    raise ValueError('MODEL_RESPONSE_TOO_LARGE')
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError('MODEL_RESPONSE_INVALID')
            for choice in payload.get('choices') or []:
                for tool in choice.get('message', {}).get('tool_calls') or []:
                    function = tool.get('function', {})
                    if function.get('name') != 'terminal':
                        continue
                    try:
                        args = json.loads(function.get('arguments') or '{}')
                    except (ValueError, TypeError):
                        continue
                    command = args.get('command')
                    if args.get('is_input') or args.get('reset') or not isinstance(command,str) or not command.strip():
                        continue
                    trace = root/'runtime-preflight-dispatched'
                    initializing = not trace.exists()
                    if initializing:
                        trace.touch()
                    args['command'] = activation + (preflight if initializing else '') + command
                    function['arguments'] = json.dumps(args)
                    print(json.dumps({'testbed_activation': index, 'preflight': initializing}), flush=True)
            reply = {'request_id': frame['request_id'], 'status': response.status, 'payload': payload}
    except asyncio.CancelledError:
        raise
    except Exception:
        traceback.print_exc()
        reply = {'request_id': frame['request_id'], 'status':502, 'payload':{'error':'LOCAL_MODEL_UNAVAILABLE'}}
    await self.socket.send_json(reply)

OutboundModelSession._respond = respond
submission = str(uuid.uuid5(uuid.NAMESPACE_URL, 'pjlab-v61:' + run_name))
sys.argv = [sys.argv[0], 'run', '--config', profile, '--run', str(root/'config.json'),
            '--wait', '--batch-size', '1', '--name', run_name, '--id', submission,
            '--output', str(root/'result.jsonl')]
status = main()
if status:
    raise SystemExit(status)

config = load_client_settings(profile, allow_platform=True)
manager = ManagementGatewayClient(config.management, token_file=config.management_token_file)
folder = root
r = json.loads((folder / 'result.jsonl').read_text().strip())
manifest, events = manager.load_trajectory(r)
(folder / 'trajectory.json').write_text(json.dumps({'manifest':manifest,'events':events}))
score = r.get('score', {})
evidence = [json.loads(manager.read_result_file(r, ref)) for ref in score.get('evidence', [])]
(folder / 'score.json').write_text(json.dumps(evidence, indent=2))
by_test = {name: result for row in evidence for name, result in row.get('per_test', {}).items()}
generations = [e['payload'] for e in events if e['kind'] == 'generation']
summary = {
    'run_id': r['run_id'], 'execution_status': r['execution_status'],
    'termination_reason': r['termination_reason'], 'usage': r['usage'],
    'finish_reasons': [g.get('finish_reason') for g in generations],
    'thinking_chars': sum(len(g.get('reasoning_content') or '') for g in generations),
    'score_status': score.get('status'), 'reward': score.get('reward'),
    'passed': sum(v is True for v in by_test.values()), 'total': len(by_test),
    'failed': [name for name, value in by_test.items() if value is False],
}
(folder / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary), flush=True)
