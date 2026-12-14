import collections
import json
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
head_log = next(root.glob('*-head-0.log'))
lines = re.findall(r'step:1 - ([^\n]+)', head_log.read_text(errors='replace'))
assert len(lines) == 1, f'Expected one completed step, got {len(lines)}'
metrics = {key: float(value) for key, value in re.findall(
    r'([\w/]+):(-?[0-9.eE+\-]+)(?=\s|$)', lines[0])}
wanted = ('training/global_step', 'actor/loss', 'actor/pg_loss', 'actor/entropy',
          'actor/grad_norm', 'actor/lr', 'critic/rewards/mean',
          'critic/rewards/min', 'critic/rewards/max')
summary = {key: metrics[key] for key in wanted}
ranks = [json.loads((root/'weight-probe'/f'rank-{i}.json').read_text()) for i in range(64)]
trajectories = [json.loads(line) for line in (root/'rollout-episodes/1.jsonl').read_text().splitlines()]
counts = collections.Counter(row['score'] for row in trajectories)
assert len(trajectories) == 64 and set(counts) <= {0, 1}
assert sum(row['score'] for row in trajectories)/64 == metrics['critic/rewards/mean']
assert metrics['training/global_step'] == 1 and metrics['actor/grad_norm'] > 0
changed = [sum(sample['changed'] for sample in row['samples']) for row in ranks]
assert any(changed)
checkpoint = pathlib.Path((root/'checkpoint.path').read_text().strip())
assert checkpoint == pathlib.Path(sys.argv[2])
index = json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
shards = sorted(set(index.values()))
assert len(index) == 1313 and len(shards) == 2
assert all((checkpoint/name).stat().st_size > 0 for name in shards)
scores = sorted((root/'dlenv-scoring').glob('candidate-*/summary.json'))
requests = sorted((root/'exchange').glob('*.request'))
score_results = [json.loads(path.with_suffix('.result').read_text()) for path in requests]
assert len(scores) == len(requests) > 0, (len(scores), len(requests))
assert all(result.get('score') in (0, 1) and result.get('uenv_run_id') for result in score_results)
assert collections.Counter(row['score'] for row in score_results)[1] == counts[1]
summary.update(rollouts_without_scorer_submission=len(trajectories)-len(scores),
    scorer_run_ids=[result['uenv_run_id'] for result in score_results],
    rollouts=len(trajectories), reward_counts=counts,
    dlenv_score_runs=len(scores), ranks_with_parameter_changes=sum(v > 0 for v in changed),
    changed_probe_values=sum(changed),
    checkpoint=str(checkpoint), checkpoint_tensors=len(index), shards=shards,
    checkpoint_bytes=sum((checkpoint/name).stat().st_size for name in shards),
    trainer_log=str(head_log))
print(json.dumps(summary, indent=2))
