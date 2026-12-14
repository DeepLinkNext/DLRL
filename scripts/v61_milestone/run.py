#!/usr/bin/env python3
"""Command-line runner for the V6.1 Harbor and PJLab checks."""

import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
CASE = 'astropy__astropy-12907'
TRAIN_TEMPLATE = 'dlrl-910b2-s2-dltrain-grpo-r5-1128'
SERVE_TEMPLATE = 'dlrl-s2-64c-e2e-r2-trained-1203'
BASE_MODEL = '/shared/Intern-S2-Preview'


def run(*args, capture=False, **kwargs):
    return subprocess.run(
        list(map(str, args)), check=True, text=True,
        stdout=subprocess.PIPE if capture else None, **kwargs
    ).stdout


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def fresh(path):
    path.mkdir(parents=True)
    return path


def harbor(args):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Harbor precheck requires a Linux x86_64 acceptance host.')
    run('docker', 'compose', 'version')
    run('docker', 'info', '--format', '{{.ServerVersion}}')
    version = run('harbor', '--version', capture=True)
    root = fresh(args.directory)
    (root / 'harbor-version.txt').write_text(version)
    (root / 'harbor-task-ref.txt').write_text(args.task + '\n')
    try:
        run('harbor', 'task', 'download', args.task, '-o', 'tasks', cwd=root)
        task = root / 'tasks' / CASE
        for name in ('task.toml', 'instruction.md', 'tests/test.sh'):
            if not (task / name).is_file():
                raise ValueError(f'Missing Harbor task file {name}')
        files = sorted(p for p in task.rglob('*') if p.is_file())
        with (root / 'task-sha256.txt').open('w') as manifest:
            for path in files:
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                manifest.write(f'{digest}  {path.relative_to(root)}\n')
        outcomes = {}
        for label, agent in (('before', 'nop'), ('reference', 'oracle')):
            with (root / f'harbor-{label}.log').open('w') as log:
                result = subprocess.run(
                    ['harbor', 'run', '-p', f'tasks/{CASE}', '-a', agent,
                     '--jobs-dir', 'jobs', '--job-name', label],
                    cwd=root, stdout=log, stderr=subprocess.STDOUT,
                )
            job = root / 'jobs' / label
            rewards = sorted(job.rglob('reward.txt'))
            outcomes[label] = {
                'harbor_exit': result.returncode,
                'rewards': [p.read_text().strip() for p in rewards],
                'verifier_logs': [str(p.relative_to(root)) for p in sorted(job.rglob('test-stdout.txt'))],
            }
        save(root / 'precheck.json', outcomes)
        print(json.dumps(outcomes, ensure_ascii=False))
        for label, expected in (('before', 0), ('reference', 1)):
            result = outcomes[label]
            if result['harbor_exit'] or len(result['rewards']) != 1 or not result['verifier_logs']:
                raise ValueError(f'{label}: incomplete Harbor result')
            if float(result['rewards'][0]) != expected:
                raise ValueError(f'{label}: unexpected reward')
    finally:
        archive = root / 'astropy-12907-harbor-report.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('jobs', 'harbor-version.txt', 'harbor-task-ref.txt', 'task-sha256.txt',
                         'precheck.json', 'harbor-before.log', 'harbor-reference.log'):
                if (root / name).exists():
                    tar.add(root / name, arcname=name)
        print(archive)


def collect(args):
    kit = args.kit.resolve()
    sys.path.insert(0, str(kit))
    from collect_one import collect_one

    spec = importlib.util.spec_from_file_location("milestone_sampler", args.sampler.resolve())
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    recording = load(args.run)
    data = recording["dataset"]
    if (recording.get("purpose") != "training" or data.get("sample_ids") != ["pandas-dev__pandas-51605"]
            or data.get("revision") != "sha256:7bafc7baf89037ba95250766b29da10c0564166be0244d06265a8e06c3a6666e"):
        raise ValueError("Use the registered pandas 51605 training specification with the corrected scorer revision.")
    if recording["limits"]["max_generations"] != 1:
        raise ValueError("The current DLTrain adapter consumes single-generation episodes.")

    async def batch(output):
        for _ in range(4):
            row = await collect_one(recording, adapter.generate, adapter.tokenizer_identity,
                                    training_id=args.training_id, training_attempt_id=args.training_attempt_id)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()

    with args.output.open("x") as output:
        asyncio.run(batch(output))
    print(args.output)


def prepare(args):
    run(sys.executable, HERE.parent / 'prepare_dltrain_uenv_replay.py',
        '--group', *args.group, '--model-id', args.model_id,
        '--parameter-version', args.parameter_version, '--pad-token-id', args.pad_token_id,
        '--output', args.output)


def kube(args, *words, **kwargs):
    return run(args.kubectl, '--kubeconfig', args.kubeconfig, '-n', args.namespace,
               '--request-timeout=30s', *words, **kwargs)


def manifest(args, template, name):
    old = json.loads(kube(args, 'get', 'vcjob', template, '-o', 'json', capture=True))
    return {'apiVersion': old['apiVersion'], 'kind': old['kind'],
            'metadata': {'name': name, 'namespace': args.namespace}, 'spec': old['spec']}


def stage_job(args, job, name, extras=()):
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{name}.json'
    save(path, job)
    files = []
    for item in extras:
        cm_name = item['metadata']['name']
        cm_path = root / f'{cm_name}.json'
        save(cm_path, item)
        existing = kube(args, 'get', 'cm', cm_name, '--ignore-not-found', '-o', 'json', capture=True)
        if existing.strip():
            if json.loads(existing).get('data') != item['data']:
                raise ValueError(f'Existing ConfigMap {cm_name} contains different inputs.')
        else:
            files += ['-f', cm_path]
    files += ['-f', path]
    kube(args, 'create', '--dry-run=server', *files)
    if args.submit:
        kube(args, 'create', *files)
    print(path)


def validate_name(value):
    if not re.fullmatch(r'[a-z0-9](?:[-a-z0-9]{0,37}[a-z0-9])?', value):
        raise ValueError('Use a Kubernetes run ID of 1–39 lowercase letters, digits and hyphens.')
    return value


def output_mount(spec, container, claim):
    if claim and claim != 'a3-weight-share':
        spec['volumes'].append({'name': 'milestone-output', 'persistentVolumeClaim': {'claimName': claim}})
        container['volumeMounts'].append({'name': 'milestone-output', 'mountPath': '/output'})
        return '/output'
    return '/shared'


def train(args):
    name = validate_name(args.run_id) + '-train'
    replay = load(args.replay)
    samples = replay.get('samples', [])
    if (replay.get('case') != 'pandas-dev__pandas-51605'
            or replay.get('provenance') != 'UEnv validated single-generation training results'
            or len(samples) != 8 or len(replay.get('uenv_group_sha256', [])) != 2
            or not all(s.get('run_id') and s.get('generation_id') for s in samples)
            or len({s['reward'] for s in samples}) < 2):
        raise ValueError('Use a replay generated by prepare from two validated 4-trajectory DLEnv groups.')
    job = manifest(args, TRAIN_TEMPLATE, name)
    tasks = job['spec']['tasks']
    if sum(t['replicas'] for t in tasks) != 2:
        raise ValueError('Unexpected DLTrain template topology.')
    first = tasks[0]['template']['spec']
    original = next(v['configMap']['name'] for v in first['volumes'] if v['name'] == 'replay')
    ref = json.loads(kube(args, 'get', 'cm', original, '-o', 'json', capture=True))
    files = dict(ref['data'])
    files['dltrain-pandas-replay.json'] = json.dumps(replay, separators=(',', ':'))
    cm_name = name + '-inputs'
    output = None
    for task in tasks:
        spec = task['template']['spec']
        container, = spec['containers']
        if int(container['resources']['requests']['huawei.com/Ascend910']) != 8:
            raise ValueError('Unexpected DLTrain card count.')
        output = output_mount(spec, container, args.claim) + '/' + name
        volume = next(v for v in spec['volumes'] if v['name'] == 'replay')
        volume['configMap']['name'] = cm_name
        command = container['command'][-1]
        command, replaced = re.subn(r'(?m)^root=/shared/[^\n]+$', 'root=' + shlex.quote(output), command)
        if replaced != 1 or '--replay /case/dltrain-pandas-replay.json' not in command:
            raise ValueError('DLTrain template command has changed.')
        before = 'mkdir -p "$root" /work/dltrain'
        if command.count(before) != 1:
            raise ValueError('DLTrain output path layout has changed.')
        preflight = '''available=$(df -PB1 "$(dirname "$root")" | awk 'END { print $4 }')
if [[ "$available" -lt 85899345920 ]]; then
    echo "DLTrain export requires 80 GiB available on the output volume" >&2
    exit 73
fi
'''
        container['command'][-1] = command.replace(before, preflight + before, 1)
    cm = {'apiVersion': 'v1', 'kind': 'ConfigMap',
          'metadata': {'name': cm_name, 'namespace': args.namespace}, 'data': files}
    stage_job(args, job, name, (cm,))
    print('DLTrain checkpoint:', output + '/final')


def serve(args):
    run_id = validate_name(args.run_id)
    name = run_id + '-' + args.phase
    job = manifest(args, SERVE_TEMPLATE, name)
    task, = job['spec']['tasks']
    spec = task['template']['spec']
    container, = spec['containers']
    if task['replicas'] != 1 or int(container['resources']['requests']['huawei.com/Ascend910']) != 2:
        raise ValueError('Unexpected DeepLinkEngine template topology.')
    mount = output_mount(spec, container, args.claim) if args.phase == 'trained' else '/shared'
    checkpoint = mount + '/' + run_id + '-train/final' if args.phase == 'trained' else BASE_MODEL
    task['template']['metadata']['labels']['app'] = name
    command = container['command'][-1]
    start = command.index('echo "Waiting for this training run')
    end = command.index("exec python3 - <<'S2_TOOL_LAUNCHER'", start)
    gates = f'test -s {shlex.quote(checkpoint + "/model.safetensors.index.json")}\n'
    if args.phase == 'trained':
        gates += f'test -s {shlex.quote(checkpoint.rsplit("/", 1)[0] + "/final-ready")}\n'
    command = command[:start] + gates + command[end:]
    old_path = '"/work/deeplinkengine-final"'
    if command.count(old_path) != 1:
        raise ValueError('DeepLinkEngine template model path has changed.')
    container['command'][-1] = command.replace(old_path, json.dumps(checkpoint))
    stage_job(args, job, name)
    print('DeepLinkEngine checkpoint:', checkpoint)


def evaluate(args):
    target = args.endpoint.rstrip('/')
    with urllib.request.urlopen(target + '/models', timeout=12) as response:
        models = json.load(response)['data']
    expected = args.model_path
    if not any(m.get('id') == 'intern-s2-preview' and m.get('root') == expected for m in models):
        raise ValueError(f'DeepLinkEngine must report intern-s2-preview at {expected}')
    folder = fresh(args.directory / args.phase)
    save(folder / 'models.json', models)
    config = load(HERE / 'astropy.json')
    config['model']['endpoint'] = target
    save(folder / 'config.json', config)
    run(args.python, HERE / 'astropy_client.py', 'run', folder, args.client_config.resolve(),
        f'{args.run_id}-{args.phase}')


def review(args):
    rows = {}
    tests = {}
    for phase in ('initial', 'trained'):
        root = args.directory / phase
        row = load(root / 'summary.json')
        checks = {k: v for item in load(root / 'score.json') for k, v in item.get('per_test', {}).items()}
        if (row['execution_status'] != 'completed' or row['score_status'] != 'ok'
                or row['thinking_chars'] != 0 or len(checks) != 15):
            raise ValueError(f'{phase}: no successfully scored 15-test run')
        if row['passed'] != sum(value is True for value in checks.values()):
            raise ValueError(f'{phase}: summary does not match the per-test scores.')
        trajectory = load(root / 'trajectory.json')
        if not any(event.get('kind') == 'tool_result' and 'UEnv testbed ready' in str(event.get('payload'))
                   for event in trajectory['events']):
            raise ValueError(f'{phase}: missing testbed preflight record.')
        requests = sorted(root.glob('request-*.json'))
        if (not requests or len(requests) != row['usage']['generation_count']
                or any(load(path)['body']['chat_template_kwargs']['enable_thinking'] is not False
                       for path in requests)):
            raise ValueError(f'{phase}: request trace does not establish thinking-disabled inference.')
        rows[phase], tests[phase] = row, checks
    if tests['initial'].keys() != tests['trained'].keys():
        raise ValueError('The two evaluation test lists differ.')
    if rows['initial']['run_id'] == rows['trained']['run_id']:
        raise ValueError('The two evaluations must have different UEnv run IDs.')
    a, b = (load(args.directory / phase / 'config.json') for phase in ('initial', 'trained'))
    for cfg in (a, b):
        cfg['model'].pop('endpoint')
    if a != b:
        raise ValueError('Evaluation parameters differ.')
    update = load(args.update)
    if (update.get('step') != 1 or update.get('ranks_with_bf16_changes', 0) < 1
            or not update.get('dltrain_revision') or not update.get('reward')):
        raise ValueError('DLTrain update evidence is incomplete.')
    result = {'engineering_evidence': True, 'dltrain': update, 'evaluation': rows,
              'per_test': tests, 'delta_passed': rows['trained']['passed'] - rows['initial']['passed']}
    save(args.directory / 'comparison.json', result)
    print(args.directory / 'comparison.json')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    p = sub.add_parser('harbor', help='run nop/oracle and archive evidence on Linux x86_64')
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--task', default=f'swe-bench/{CASE}@latest')
    p.set_defaults(handler=harbor)
    p = sub.add_parser('collect', help='collect one group of four real DLEnv training trajectories')
    p.add_argument('--kit', type=Path, required=True, help='DLEnv kit examples/framework/pandas directory')
    p.add_argument('--run', type=Path, required=True, help='matching registered training run JSON')
    p.add_argument('--sampler', type=Path, required=True, help='adapter with generate and tokenizer_identity')
    p.add_argument('--training-id', required=True)
    p.add_argument('--training-attempt-id', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(handler=collect)
    p = sub.add_parser('prepare', help='build DLTrain replay from two real UEnv groups')
    p.add_argument('--group', type=Path, nargs=2, required=True)
    p.add_argument('--model-id', default='intern-s2-preview')
    p.add_argument('--parameter-version', type=int, required=True)
    p.add_argument('--pad-token-id', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(handler=prepare)
    for name, handler in (('train', train), ('serve', serve)):
        p = sub.add_parser(name, help=f'dry-run or submit the 910B2 {name} job')
        p.add_argument('--directory', type=Path, required=True)
        p.add_argument('--run-id', required=True)
        p.add_argument('--kubeconfig', type=Path, required=True)
        p.add_argument('--kubectl', default='kubectl')
        p.add_argument('--namespace', default='llm-test')
        p.add_argument('--claim', help='authorized alternate checkpoint PVC mounted at /output')
        p.add_argument('--submit', action='store_true')
        if name == 'train':
            p.add_argument('--replay', type=Path, required=True)
        else:
            p.add_argument('--phase', choices=('initial', 'trained'), required=True)
        p.set_defaults(handler=handler)
    p = sub.add_parser('eval', help='have DLEnv score one Astropy checkpoint')
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--phase', choices=('initial', 'trained'), required=True)
    p.add_argument('--endpoint', required=True, help='reachable OpenAI model endpoint ending in /v1')
    p.add_argument('--model-path', required=True, help='exact expected model root from /v1/models')
    p.add_argument('--client-config', type=Path, required=True)
    p.add_argument('--python', default=sys.executable, help='Python with the approved UEnv bridge installed')
    p.set_defaults(handler=evaluate)
    p = sub.add_parser('review', help='compare both DLEnv scores and verify DLTrain update evidence')
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--update', type=Path, required=True)
    p.set_defaults(handler=review)
    args = cli.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
