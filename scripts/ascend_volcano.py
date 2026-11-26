"""Volcano job and PVC artifact transport for the PJLab 910B2 cluster."""

import base64
from contextlib import contextmanager
import io
import json
import os
import shlex
import subprocess

from launch import checked

JOB_RESOURCE = "jobs.batch.volcano.sh"


def kubectl(settings, *args, **kwargs):
    env = dict(os.environ)
    if settings.get("https_proxy"):
        env["HTTPS_PROXY"] = settings["https_proxy"]
    command = [settings.get("kubectl", "kubectl"), "--kubeconfig", settings["kubeconfig"],
               "--namespace", settings["namespace"], "--request-timeout=30s", *args]
    return subprocess.run(command, env=env, **kwargs)


def invoke(settings, *args, payload=None):
    return checked(kubectl(settings, *args, text=True, input=payload, capture_output=True))


def create(settings, document, dry_run=False):
    dry = ["--dry-run=server"] if dry_run else []
    return invoke(settings, "create", *dry, "-f", "-", "-o", "name", payload=json.dumps(document))


def pod_template(settings, volumes, container):
    return {
        "restartPolicy": "Never", "automountServiceAccountToken": False,
        "imagePullSecrets": [{"name": settings["image_pull_secret"]}],
        "nodeSelector": settings["node_selector"], "volumes": volumes, "containers": [container],
    }


def pvc(settings):
    return {"name": "runs", "persistentVolumeClaim": {"claimName": settings["pvc"]}}


def manifest(job, worker_args, archive):
    config = job["volcano"]
    name = job["name"]
    source = f"{name}-source"
    encoded = base64.b64encode(archive).decode("ascii")
    if len(encoded) > 900_000:
        raise ValueError("DLRL source archive exceeds the configured ConfigMap payload limit")
    source_map = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": source},
                  "binaryData": {"source.tgz": encoded}}
    volumes = [pvc(config), {"name": "source", "configMap": {"name": source}},
               {"name": "frozen", "configMap": {"name": config["data_configmap"]}},
               {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}}]
    mounts = [{"name": "runs", "mountPath": "/shared"},
              {"name": "source", "mountPath": "/dlrl-source", "readOnly": True},
              {"name": "frozen", "mountPath": "/frozen", "readOnly": True},
              {"name": "shm", "mountPath": "/dev/shm"}]
    out = job["remote_output"]
    init = 'run=$1; mkdir -p "$(dirname "$run")"; mkdir -- "$run"; mkdir -- "$run/source"; '
    init += 'tar -xzf /dlrl-source/source.tgz -C "$run/source"; '
    init += 'exec bash "$run/source/scripts/ascend_worker.sh" "$@"'
    command = ["bash", "-ec", init, "dlrl", out, f"{out}/source/scripts/volcano_910b2_env.sh", *worker_args]
    resource = config["npu_resource"]
    requests = {"cpu": config.get("cpu", "24"), "memory": config.get("memory", "160Gi"),
                resource: str(job["devices"])}
    container = {"name": "train", "image": config["image"], "command": command, "volumeMounts": mounts,
                 "env": [{"name": "DLRL_ASCEND_WHEEL_ROOT", "value": config["wheel_root"]}],
                 "resources": {"requests": requests, "limits": {resource: str(job["devices"])}}}
    job_template = pod_template(config, volumes, container)
    document = {"apiVersion": "batch.volcano.sh/v1alpha1", "kind": "Job",
                "metadata": {"name": name, "labels": {"app": "dlrl-910b2-oneclick"}},
                "spec": {"queue": config["queue"], "schedulerName": "volcano", "minAvailable": 1, "maxRetry": 0,
                         "tasks": [{"name": "train", "replicas": 1,
                                    "template": {"spec": job_template}}]}}
    return source_map, document


def status(job):
    phase = invoke(job["volcano"], "get", JOB_RESOURCE, job["name"],
                   "-o", "jsonpath={.status.state.phase}").strip()
    state = {"": "Inqueue", "Pending": "Inqueue", "Inqueue": "Inqueue", "Running": "Running",
             "Completing": "Running", "Completed": "Succeeded", "Failed": "Failed", "Aborted": "Failed",
             "Terminated": "Stopped", "Aborting": "Running", "Terminating": "Running",
             "Restarting": "Inqueue"}.get(phase)
    if state is None:
        raise ValueError(f"Unrecognized Volcano phase: {phase}")
    return job["name"], state


@contextmanager
def reader(job):
    config = job["volcano"]
    # On terminal jobs a separate CPU pod can read the same PVC without holding training NPUs.
    name = f"{job['name']}-read"
    container = {"name": "read", "image": config["image"], "command": ["sleep", "600"],
                 "resources": {"requests": {"cpu": "1", "memory": "1Gi"}},
                 "volumeMounts": [{"name": "runs", "mountPath": "/shared", "readOnly": True}]}
    spec = pod_template(config, [pvc(config)], container)
    spec["activeDeadlineSeconds"] = 600
    create(config, {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name}, "spec": spec})
    try:
        invoke(config, "wait", "--for=condition=Ready", f"pod/{name}", "--timeout=180s", "--request-timeout=200s")
        yield name
    finally:
        invoke(config, "delete", "pod", name, "--wait=false", "--ignore-not-found")


def transport(job, script, run, subdir, archive):
    with reader(job) as pod:
        kubectl(job["volcano"], "exec", "-i", pod, "--", "bash", "-s", "--", run, subdir,
                input=script, stdout=archive, check=True)


def archive_source(write_bundle):
    buffer = io.BytesIO()
    write_bundle(buffer)
    return buffer.getvalue()
