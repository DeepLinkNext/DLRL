import os, pathlib, subprocess, sys
base=pathlib.Path(sys.argv[1])
phase=sys.argv[2]
args=sys.argv[3:]
name=phase if phase in ('relay-initial','relay-trained','supervisor','finalize') else 'run'
work=base if phase in ('relay-initial','relay-trained','supervisor','finalize') else base/phase
lock=work/f'{name}.launch'
try:
    lock.touch(exist_ok=False)
except FileExistsError:
    print(f'{phase}: already launched')
    raise SystemExit(0)
f=(work/f'{name}.log').open('ab',buffering=0)
p=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,cwd=work,
                   start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
(work/f'{name}.pid').write_text(str(p.pid))
print(f'{phase}: {p.pid}')
