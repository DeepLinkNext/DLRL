from datetime import datetime,timezone
import base64,json,re,shlex,sys
from pathlib import Path
import launch
framework,task,*phase_arg=sys.argv[1:]
phase=phase_arg[0] if phase_arg else 'smoke'
assert phase in {'smoke','formal'}
resume = phase_arg[1] if len(phase_arg) > 1 else ''
assert not resume or (framework, task, phase) == ('nemo', 'code', 'formal')
budget = '00:03:21:00' if resume else '00:05:00:00'
partition,nodes=('archp',1) if phase=='smoke' else ('agent',2)
assert (framework,task) in {('verl','code'),('nemo','math'),('verl','math'),('nemo','code')}
repo=Path(__file__).resolve().parents[1]
root=repo/'dlrl-results'/'intern-s2-grpo-5h'
name=f'dlrl-s2-{framework}-{task}-{phase}-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S')
receipt=root/name
receipt.mkdir()
source=launch.STAGE+'/jobs/'+('dlrl-intern-s2-code-grpo-16g-1126-231602' if task=='code' else 'dlrl-intern-s2-math-grpo-16g-1126-232207')
code=launch.STAGE+'/jobs/'+name
out=launch.CHECKPOINTS+'/intern-s2-preview/'+task+'/'+name
original='/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--internlm--Intern-S2-Preview/snapshots/4f57cab513689b089019fce4ad24e26520df183c'
model=code+'/model'
body='set -eo pipefail\n'+launch.CLUSTER_ENV+'''
stage=$3
code=$4
out=$5
source_dir=$6
original=$7
framework=$8
task=$9
phase=${10}
resume=${11}
mkdir -- "$code" "$out"
ln -s "$source_dir/train.slime.jsonl" "$code/"
if [[ -n "$resume" ]]; then
   python3 - "$resume" <<'PYRESUME'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
assert json.loads((root / "latest_checkpoint_status.json").read_text())["last_checkpoint_step"] == 10
assert json.loads((root / "step_10/training_info.json").read_text())["total_steps"] == 10
assert (root / "step_10/policy/optimizer").is_dir()
PYRESUME
   mkdir "$out/resume"
   cp -al -- "$resume/step_10" "$out/resume/step_10"
   cp -- "$resume/latest_checkpoint_status.json" "$out/resume/"
fi
(cd -- "$source_dir" && sha256sum --check --quiet inputs.sha256)
'''
files={'trainer.sh':Path('scripts/intern_s2_grpo_smoke.sh'),'taco_reward.py':Path('scripts/taco_reward.py'), 'prepare_nemo_grpo_reward.py':Path('scripts/prepare_nemo_grpo_reward.py')}
if task=='code':
 files['taco_judge.py']=Path('scripts/taco_judge.py')
if phase=='formal':
 for file in ('consolidate_nemo_policy.sh','verify_recovered_weights.py'):
  files[file]=Path('scripts')/file
if framework=='verl':
 files['prepare_verl_grpo_budget.py']=Path('scripts/prepare_verl_grpo_budget.py')
files['prepare_intern_s2_text_checkpoint.py']=Path('scripts/prepare_intern_s2_text_checkpoint.py')
for target,local in files.items():
 payload=base64.encodebytes((repo / local).read_bytes()).decode()
 body+=f'base64 -d > "$code/{target}" <<\'DLRLFILE\'\n{payload}DLRLFILE\n'
body+='''
mkdir "$code/math_reference"
if [[ "$task" == math && "$framework" == nemo ]]; then
 ln -s "$stage/frameworks/envs/dlrl-slime-v032-cu129/lib/python3.12/site-packages/pylatexenc" "$code/"
fi
cp "$stage/slime-intern-s2-overlay-ce-v1/slime/rollout/rm_hub/"{deepscaler,math_utils}.py "$code/math_reference/"
cat > "$code/verl_reward.py" <<'PYENV'
import asyncio
from taco_reward import check_answer

async def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if data_source == "taco":
        return float(await check_answer("train", ground_truth, solution_str))
    from math_reference.deepscaler import get_deepscaler_rule_based_reward
    return float(get_deepscaler_rule_based_reward(solution_str, ground_truth))
PYENV
python3 "$code/prepare_intern_s2_text_checkpoint.py" "$original" "$code/model"
python3 - "$code" "$task" <<'PYMODEL'
from pathlib import Path
import json,sys
code=Path(sys.argv[1])
rows=[json.loads(line) for line in (code/'train.slime.jsonl').open()]
assert len(rows)==(1024 if sys.argv[2]=='code' else 1536)
with (code/'train.jsonl').open('w') as stream:
 for row in rows:
  assert len(row['prompt'])==1
  stream.write(json.dumps({'input':row['prompt'][0]['content'],'output':str(row['label'])})+'\\n')
PYMODEL
head -16 "$code/train.jsonl" > "$code/validation.jsonl"
if [[ "$framework" == verl ]]; then
 py=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu/bin/python
 "$py" - "$code" "$task" <<'PYDATA'
from pathlib import Path
import json,sys
import pyarrow as pa
import pyarrow.parquet as pq
root=Path(sys.argv[1]); tag='taco' if sys.argv[2]=='code' else 'math'
rows=[json.loads(l) for l in (root/'train.slime.jsonl').open()]
pq.write_table(pa.Table.from_pylist([{'prompt':r['prompt'],'data_source':tag,'reward_model':{'ground_truth':str(r['label']),'style':'rule'},'extra_info':{'index':i}} for i,r in enumerate(rows)]),root/'train.parquet')
PYDATA
fi
if [[ "$framework" == nemo ]]; then
   python3 "$code/prepare_nemo_grpo_reward.py" "$stage/nemo-overlay-ce-v1" "$code/nemo-overlay" "$task"
fi
if [[ "$phase" == formal ]]; then
 ln -s "$source_dir/"{frameworks,perf-deps,run-evaluation.sh} "$code/"
 if [[ "$task" == math ]]; then
   ln -s "$source_dir/"{aime2026.parquet,eval_math_sglang.py} "$code/"
 else
   ln -s "$source_dir/eval_taco_greedy.py" "$code/"
 fi
fi
if [[ "$framework" == verl ]]; then
 python3 "$code/prepare_verl_grpo_budget.py" "$stage/verl-overlay-ce-v1" "$code/verl-overlay" "$phase"
fi
if [[ "$task" == code ]]; then
   ln -s "$source_dir/"{cases.jsonl,test-100.jsonl,taco_official} "$code/"
   judge_args=()
   if [[ "$phase" == formal ]]; then judge_args+=(--start "$out/judge.requested"); fi
   nohup python3 -u "$code/taco_judge.py" serve --done "$out/job.exit" "${judge_args[@]}" --workers 12 > "$out/taco-judge.log" 2>&1 < /dev/null &
   pid=$!
   for ((i=0; i<280; i++)); do
       if [[ -f "$code/judge/ready" ]]; then break; fi
       if ! kill -0 "$pid" 2>/dev/null; then tail -8 "$out/taco-judge.log" >&2; exit 1; fi
       sleep 1
   done
   test -f "$code/judge/ready"
fi
(
 cd -- "$code"
 files=(train.slime.jsonl train.jsonl)
 if [[ -f train.parquet ]]; then files+=(train.parquet); fi
 if [[ "$task" == code ]]; then files+=(cases.jsonl test-100.jsonl); fi
 if [[ -f aime2026.parquet ]]; then files+=(aime2026.parquet); fi
 sha256sum "${files[@]}" > "$out/inputs.sha256"
)
printf "DLRL_NAMESPACE=%s\\n" "$NAMESPACE"
'''
cmd=[launch.GPU_RUN,partition,str(nodes),'8',name,'bash',code+'/trainer.sh',framework,task,launch.STAGE,model,out,str(nodes),phase,original,budget]
body+='CPU_PER_GPU=8 MEM_PER_CPU=16 '+shlex.join(cmd)+'\n'
(receipt/'submission.sh').write_text(body)
j={'name':name,'framework':framework,'scenario':task,'partition':partition,'phase':phase,'nodes':nodes,'gpus':nodes*8,'stage':code,'remote_output':out,'host':'PJT-via-Fudan','resume_source':resume or None,'training_budget':budget}
launch.write_json(receipt/'job.json',j)
r=launch.remote(j['host'],body,launch.GPU_RUN,partition,launch.STAGE,code,out,source,original,framework,task,phase,resume)
log=r.stdout+r.stderr
(receipt/'scheduler.log').write_text(log)
rid=re.search(r'created rjob_name:\s*(\S+)',log)
ns=re.search(r'^DLRL_NAMESPACE=(\S+)',log,re.M)
if not (rid and ns):
 print(log[-4500:]); raise SystemExit(1)
j.update(id=rid[1],namespace=ns[1])
j['job_url']=launch.hopper_job_url(j)
launch.write_json(receipt/'job.json',j)
print(j['job_url'])
