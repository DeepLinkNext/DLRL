#!/usr/bin/env python3
"""Run the previously validated 64-card veRL → DLEnv → DeepLinkEngine workflow."""

import argparse
import datetime
import getpass
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'e2e'
ENGINE_IMAGE = 'registry2.d.pjlab.org.cn/ccr-huawei-infer/vllm-ascend:v0.30.0rc1-a2'
BASE_MODEL = '/shared/Intern-S2-Preview'
TRAINED_MODEL = '/work/deeplinkengine-final'
WORK = '/work/online'
PY = WORK + '/venv/bin/python'
LABEL = 'v61-online-run'
PORTS = {'initial': 24663, 'trained': 24664}


def emit(value):
    return json.dumps(value, ensure_ascii=False)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class Workflow:
    def __init__(self, args):
        self.args = args
        self.tag = args.run_id
        self.output = args.directory.resolve() / self.tag
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = f'/shared/jitao-dlrl-910b2-{self.tag}'
        self.names = {phase: f'{self.tag}-{phase}' for phase in ('train', 'initial', 'trained', 'helper')}

    def note(self, phase, **fields):
        entry = emit({'time': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                      'phase': phase, **fields})
        print(entry, flush=True)
        with (self.output / 'status.jsonl').open('a') as log:
            log.write(entry + '\n')

    def kube(self, *args, data=None, timeout=22):
        cmd = [self.args.kubectl, '--kubeconfig', str(self.args.kubeconfig),
               '-n', self.args.namespace, f'--request-timeout={timeout}s', *map(str, args)]
        for attempt in range(4):
            try:
                proc = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout + 12)
                error = proc.stderr.decode(errors='replace').strip()
                if proc.returncode == 0:
                    return proc.stdout
            except subprocess.TimeoutExpired:
                error = 'kubectl timeout'
            transient = ('EOF', 'deadline exceeded', 'request canceled', 'connection reset',
                         'websocket', 'context cancellation', 'Client.Timeout', 'kubectl timeout',
                         'TTL expired', 'proxyconnect tcp')
            if not any(failure.lower() in error.lower() for failure in transient):
                break
            time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f'kubectl {args[0]}: {error}')

    def get(self, kind, name):
        data = self.kube('get', kind, name, '--ignore-not-found', '-o', 'json')
        return json.loads(data) if data.strip() else None

    def owned(self, kind, phase):
        job = self.get(kind, self.names[phase])
        if job and job['metadata'].get('labels', {}).get(LABEL) != self.tag:
            raise RuntimeError(f"{self.names[phase]} already exists under a different owner")
        return job

    def exec(self, *args, data=None, timeout=22):
        flags = ('-i',) if data is not None else ()
        return self.kube('exec', *flags, self.names['helper'], '--', *args, data=data, timeout=timeout)

    def file(self, path):
        return self.exec('sh', '-c', 'if test -s "$1"; then cat "$1"; fi', 'sh', path)

    def wait_file(self, path, seconds, job=None):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            body = self.file(path)
            if body:
                return body
            if job:
                obj = self.owned('vcjob', job)
                phase = (obj or {}).get('status', {}).get('state', {}).get('phase')
                if phase in ('Failed', 'Aborted', 'Terminated'):
                    raise RuntimeError(f'{self.names[job]} ended with {phase}. Check its pod logs.')
            time.sleep(10)
        raise TimeoutError(f'Timed out waiting for {path}')

    def manifests(self):
        manifests = {}
        for phase in ('train', 'initial', 'trained'):
            source = ASSETS / ('train.json' if phase == 'train' else 'serve.json')
            job = json.loads(source.read_text().replace('__RUN_ROOT__', self.root)
                             .replace('__JOB_NAME__', self.names[phase]))
            job['metadata'].update(namespace=self.args.namespace, labels={LABEL: self.tag})
            if phase == 'initial':
                spec = job['spec']['tasks'][0]['template']['spec']
                script = spec['containers'][0]['command'][-1]
                start = script.index('echo "Waiting for this training run')
                end = script.index("exec python3 - <<'S2_TOOL_LAUNCHER'", start)
                spec['containers'][0]['command'][-1] = (script[:start] + script[end:]).replace(
                    f'"{TRAINED_MODEL}"', f'"{BASE_MODEL}"')
                spec['containers'][0]['resources']['requests']['ephemeral-storage'] = '100Gi'
            manifests[phase] = job
        manifests['helper'] = {
            'apiVersion': 'v1', 'kind': 'Pod',
            'metadata': {'name': self.names['helper'], 'namespace': self.args.namespace,
                         'labels': {LABEL: self.tag}},
            'spec': {
                'automountServiceAccountToken': False, 'activeDeadlineSeconds': 14400,
                'restartPolicy': 'Never', 'imagePullSecrets': [{'name': 'registry-pjlab'}],
                'nodeSelector': {'host-arch': 'huawei-arm',
                                 'node.kubernetes.io/npu.chip.name': '910B2'},
                'volumes': [{'name': 'shared', 'persistentVolumeClaim': {'claimName': 'a3-weight-share'}},
                            {'name': 'work', 'emptyDir': {}}],
                'containers': [{'name': 'controller', 'image': ENGINE_IMAGE,
                                'command': ['sleep', '14400'],
                                'resources': {'requests': {'cpu': '2', 'memory': '2Gi'},
                                              'limits': {'cpu': '4', 'memory': '8Gi'}},
                                'volumeMounts': [{'name': 'shared', 'mountPath': '/shared'},
                                                 {'name': 'work', 'mountPath': '/work'}]}],
            },
        }
        for phase, obj in manifests.items():
            write(self.output / f'{phase}-job.json', obj)
        return manifests

    def submit(self, phase, kind='vcjob'):
        if not self.owned(kind, phase):
            self.kube('create', '-f', self.output / f'{phase}-job.json')
            self.note('submitted', job=self.names[phase])

    def wait_helper(self):
        for _ in range(50):
            pod = self.owned('pod', 'helper')
            conditions = (pod or {}).get('status', {}).get('conditions', [])
            if any(c['type'] == 'Ready' and c['status'] == 'True' for c in conditions):
                return
            time.sleep(4)
        raise TimeoutError('CPU helper Pod did not become ready')

    def bundle(self):
        source = self.args.uenv_assets
        wheels = source / 'arm64-wheelhouse'
        updated = source / 'astropy-32c-client'
        packages = list(sorted(p for p in wheels.glob('*.whl')
                               if not p.name.startswith(('uenv_bridge-', 'uenv_sdk-'))))
        newest = [updated / 'uenv_bridge-0.2.13-py3-none-any.whl',
                  updated / 'uenv_sdk-0.1.6-py3-none-any.whl']
        if not packages or not all(p.is_file() for p in (*newest, source / 'ca.crt')):
            raise ValueError('Missing offline UEnv ARM64 wheels or CA. Check --uenv-assets.')
        targets = {path: 'wheelhouse/' + path.name for path in (*packages, *newest)}
        targets.update({source / 'ca.crt': 'ca.crt',
                        HERE / 'astropy_client.py': 'astropy_client.py',
                        HERE / 'astropy.json': 'astropy.json'})
        targets.update({path: path.relative_to(ASSETS).as_posix()
                        for path in ASSETS.rglob('*')
                        if path.is_file() and path.suffix in ('.py', '.sh', '.json')
                        and path.name not in ('train.json', 'serve.json')})
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w:gz') as bundle:
            for path, name in targets.items():
                bundle.add(path, arcname=name)
        return archive.getvalue()

    def setup(self, bundle):
        if self.file(f'{WORK}/ready'):
            return
        self.exec('sh', '-ceu', 'umask 077; mkdir -p "$1"; tar -xzf - -C "$1"', 'sh', WORK,
                  data=bundle, timeout=160)
        self.exec('sh', '-ceu', '''
            umask 077
            python3 -m venv "$1/venv"
            "$1/venv/bin/python" -m pip install --no-index --find-links "$1/wheelhouse"                 uenv-bridge==0.2.13 uenv-sdk==0.1.6
            "$1/venv/bin/python" -c 'from uenv.bridge.management_gateway import ManagementGatewayClient'
            mkdir -p "$1/initial" "$1/trained" "$2/e2e/provenance"
            cp "$1"/scratch/*.py "$2/e2e/provenance/"
            if test ! -s "$2/e2e/transfer.key"; then
                "$1/venv/bin/python" -c 'import secrets; print(secrets.token_hex(32))' > "$2/e2e/transfer.key"
            fi
        ''', 'sh', WORK, self.root, timeout=160)
        if self.args.uenv_token_file:
            token = self.args.uenv_token_file.read_text().strip()
        else:
            token = getpass.getpass('UEnv API token: ').strip()
        if not re.fullmatch(r'uenv_[A-Za-z0-9_-]+', token):
            raise ValueError('Expected a UEnv API token from your existing account.')
        self.exec('sh', '-ceu', '''
            umask 077
            cat > "$1/token"
            cp "$1/token" "$1/rewards/token"
            for path in "$1" "$1/rewards"; do
                printf "platform: %s\ntoken_file: %s/token\n" "$2" "$path" > "$path/client.yaml"
            done
            echo ready > "$1/ready"
        ''', 'sh', WORK, self.args.uenv_url, data=(token + '\n').encode())

    def launch(self, phase, *command):
        self.exec(PY, WORK + '/start.py', WORK, phase, *command)

    def wait_model(self, phase, expected):
        for _ in range(180):
            pod = self.get('pod', self.names[phase] + '-replica-0')
            if pod and pod.get('status', {}).get('phase') in ('Failed', 'Succeeded'):
                raise RuntimeError(f'Inference Pod {self.names[phase]} has stopped.')
            ip = (pod or {}).get('status', {}).get('podIP')
            if ip:
                result = self.exec(PY, '-c', '''
import json, sys, urllib.request
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(sys.argv[1], timeout=4) as r:
        rows = json.load(r)['data']
    for model in rows:
        if model.get('id') == 'intern-s2-preview' and model.get('root') == sys.argv[2]:
            print(json.dumps(model))
except (ValueError, OSError, KeyError):
    pass
''', f'http://{ip}:8000/v1/models', expected)
                if result.strip():
                    return ip, json.loads(result)
            time.sleep(10)
        raise TimeoutError(f'{phase} model did not become ready')

    def score(self, phase, expected):
        folder = WORK + '/' + phase
        if not self.file(folder + '/exit'):
            ip, receipt = self.wait_model(phase, expected)
            port = str(PORTS[phase])
            self.launch('relay-' + phase, PY, WORK + '/relay.py', ip, port)
            self.exec(PY, '-c', '''
import json, pathlib, sys, urllib.request, time
folder, port, expected = sys.argv[1:4]
endpoint = 'http://127.0.0.1:' + port + '/v1'
for i in range(12):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(endpoint+'/models', timeout=3) as r:
            models = json.load(r)['data']
        assert any(m['id']=='intern-s2-preview' and m['root']==expected for m in models)
        break
    except OSError:
        if i == 11:
            raise
        time.sleep(1)
folder = pathlib.Path(folder)
cfg = json.loads((folder.parent/'astropy.json').read_text())
cfg['model']['endpoint'] = endpoint
(folder/'config.json').write_text(json.dumps(cfg))
(folder/'models.json').write_text(sys.argv[4])
''', folder, port, expected, emit(receipt))
            self.launch(phase, 'env', f'UENV_CA_CERT={WORK}/ca.crt', 'sh', WORK + '/phase.sh',
                        WORK + '/astropy_client.py', folder, WORK + '/client.yaml',
                        f'{self.tag}-{phase}', PY)
            self.note('eval_started', role=phase)
        if self.wait_file(folder + '/exit', 940).strip() != b'0':
            raise RuntimeError(f'{phase} evaluation failed. Check {folder}/run.log in the helper Pod.')
        score = json.loads(self.file(folder + '/summary.json'))
        if score['execution_status'] != 'completed' or score['score_status'] != 'ok' or score['total'] != 15:
            raise RuntimeError(f'{phase} did not return a valid 15-test score')
        self.note('scored', role=phase, passed=score['passed'], reward=score['reward'])

    def stop(self, phase):
        job = self.owned('vcjob', phase)
        status = (job or {}).get('status', {}).get('state', {}).get('phase')
        if not job or status in ('Failed', 'Aborted', 'Completed', 'Terminated', 'Aborting'):
            return
        name = self.names[phase]
        command = {
            'apiVersion': 'bus.volcano.sh/v1alpha1', 'kind': 'Command',
            'metadata': {'name': name + '-stop', 'namespace': self.args.namespace},
            'action': 'AbortJob', 'reason': 'EvaluationComplete',
            'target': {'apiVersion': job['apiVersion'], 'kind': job['kind'],
                       'name': name, 'uid': job['metadata']['uid']},
        }
        if not self.get('commands.bus.volcano.sh', name + '-stop'):
            self.kube('create', '-f', '-', data=emit(command).encode())

    def archive(self, phase):
        logs = self.kube('logs', self.names[phase] + '-replica-0', timeout=30)
        self.exec('cp', '-a', f'{WORK}/{phase}', self.root + '/e2e/')
        self.exec('sh', '-ceu', 'cat > "$1"', 'sh',
                  f'{self.root}/e2e/{phase}-serving.log', data=logs)

    def run(self, bundle):
        self.submit('helper', 'pod')
        self.wait_helper()
        self.setup(bundle)
        if not self.file(WORK + '/initial/exit'):
            self.submit('initial')
        self.score('initial', BASE_MODEL)
        if not self.file(self.root + '/e2e/initial-serving.log'):
            self.archive('initial')
        self.stop('initial')
        if not self.file(self.root + '/head.exit'):
            self.launch('rewards', 'env', f'UENV_CA_CERT={WORK}/ca.crt',
                        f'UENV_PLATFORM_URL={self.args.uenv_url}', f'DLRL_RUN_ID={self.tag}',
                        PY, WORK + '/rewards/bridge.py', WORK + '/rewards', self.root)
            self.exec('sh', '-ceu', 'kill -0 "$(cat "$1/rewards/run.pid")"', 'sh', WORK)
        self.submit('train')
        # Start the two-card receiver only after Volcano has placed the 64 training cards.
        if not self.owned('vcjob', 'trained'):
            for _ in range(215):
                raw = self.kube('get', 'pods', '-l', 'volcano.sh/job-name=' + self.names['train'], '-o', 'json')
                pods = json.loads(raw)['items']
                if len(pods) == 8 and all(p['spec'].get('nodeName') for p in pods):
                    break
                time.sleep(6)
            else:
                raise TimeoutError('The eight-node training job is still waiting for allocation.')
            self.submit('trained')
        if self.wait_file(self.root + '/head.exit', 4700, 'train').strip() != b'0':
            raise RuntimeError('The training or checkpoint handoff failed. See the shared head log.')
        training = json.loads(self.wait_file(self.root + '/e2e/training.json', 45))
        proof = json.loads(self.wait_file(self.root + '/e2e/serve-copy.ok', 45))
        if proof.get('target') != TRAINED_MODEL or sum(name.endswith('.safetensors') for name in proof['files']) != 3:
            raise RuntimeError('Missing the complete three-shard transfer receipt.')
        self.note('updated', loss=training['actor/loss'], reward=training['critic/rewards/mean'])
        self.score('trained', TRAINED_MODEL)
        if not self.file(self.root + '/e2e/trained-serving.log'):
            self.archive('trained')
        self.exec(PY, WORK + '/compare.py', WORK)
        compare = json.loads(self.file(WORK + '/comparison.json'))
        report = {'run_id': self.tag, 'training_backend': 'veRL', 'jobs': self.names,
                  'training': training, 'evaluation': compare, 'shared_path': self.root + '/e2e'}
        write(self.output / 'report.json', report)
        self.exec('sh', '-ceu', 'cat > "$1"; rm -f "$2/token" "$2/client.yaml" '
                  '"$2/rewards/token" "$2/rewards/client.yaml"',
                  'sh', self.root + '/e2e/report.json', WORK, data=emit(report).encode())
        self.stop('trained')
        self.kube('delete', 'pod', self.names['helper'], '--wait=false')
        self.note('completed', report=str(self.output / 'report.json'), shared=report['shared_path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kubectl', default='kubectl')
    parser.add_argument('--kubeconfig', type=Path, required=True)
    parser.add_argument('--namespace', default='llm-test')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--directory', type=Path, default=Path('v61-runs'))
    parser.add_argument('--uenv-assets', type=Path, default=Path('/tmp/uenv-guide-review.kDR0z7'))
    parser.add_argument('--uenv-url', default='https://8.130.75.157:8888')
    parser.add_argument('--uenv-token-file', type=Path)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,26}[a-z0-9])?', args.run_id):
        parser.error('Use a unique DNS-style run ID of up to 28 characters.')
    if args.uenv_url.rstrip('/') != 'https://8.130.75.157:8888':
        parser.error('This workflow is pinned to the verified PJLab UEnv platform.')
    ctl = Workflow(args)
    manifests = ctl.manifests()
    try:
        for phase in manifests:
            kind = 'pod' if phase == 'helper' else 'vcjob'
            if not ctl.owned(kind, phase):
                ctl.kube('create', '--dry-run=server', '-f', ctl.output / f'{phase}-job.json')
        ctl.note('dry_run_ok', directory=str(ctl.output), jobs=ctl.names)
        if args.submit:
            if (ctl.output / 'report.json').exists() and not ctl.owned('pod', 'helper'):
                raise ValueError('This run already has a report. Use a fresh run ID for a new run.')
            ctl.run(ctl.bundle())
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        ctl.note('blocked', error=str(exc))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
