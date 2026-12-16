#!/usr/bin/env bash
# Train rnn configs on a Colab GPU with the `colab` CLI (google-colab-cli), then bring the run directories home.
#
#   scripts/colab_train.sh new    SESSION [GPU]        allocate a VM (default T4); billable until `stop`
#   scripts/colab_train.sh push   SESSION              upload src/, configs/, the features parquet; check torch + GPU
#   scripts/colab_train.sh start  SESSION CHAIN...     launch each chain detached (chains share the GPU);
#                                                    a chain is a.yaml or a.yaml+b.yaml (run one after the other)
#   scripts/colab_train.sh status SESSION              GPU use + last lines of every log
#   scripts/colab_train.sh pull   SESSION RUN...       download results/metrics/<RUN>/ (incl. checkpoints and predictions)
#   scripts/colab_train.sh stop   SESSION              release the VM
#
# Only `colab exec` / `upload` / `download` are used (no ssh key needed). The VM's preinstalled torch / pandas /
# sklearn / pyyaml are used as they are; versions are recorded in each run's run_info.json. The local commit hash is
# passed as GIT_COMMIT because the VM has no .git. A config that exists on the VM is never overwritten:
# `src.train` refuses an existing run directory.
set -euo pipefail
cd "$(dirname "$0")/.."

cmd=${1:?command}; S=${2:?session name}; shift 2
R=/content/proj
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

remote_py() { colab exec -s "$S"; }   # Python on stdin

case "$cmd" in
  new)
    colab new -s "$S" --gpu "${1:-T4}" ;;
  push)
    tar -cf "$tmp/proj.tar" src configs data/processed/frames_inferno.parquet data/processed/features_inferno.json \
      data/processed/split.csv data/processed/cv_folds.csv
    ls -lh "$tmp/proj.tar"
    # one large upload times out (~30 s write limit), so send small parts (2 MB) to /content (upload does not create
    # directories) and rejoin them on the VM, checked by sha256
    sum=$(shasum -a 256 "$tmp/proj.tar" | cut -d' ' -f1)
    split -b "${CHUNK:-2m}" "$tmp/proj.tar" "$tmp/part_"   # 8m timed out on some VMs; CHUNK=8m to override
    remote_py <<< 'import glob, os; [os.remove(f) for f in glob.glob("/content/part_*") + glob.glob("/content/proj.tar")]'
    for p in "$tmp"/part_*; do
      for try in 1 2 3 4 5 6; do
        colab upload -s "$S" "$p" "/content/$(basename "$p")" 2>&1 | grep -q "Uploaded" && break   # exit code is 0 even on failure
        echo "retry $(basename "$p") ($try)"; [ $try = 6 ] && { echo "upload failed"; exit 1; }; sleep 20
      done
      echo -n "."
    done; echo
    remote_py <<EOF
import hashlib, subprocess, sys, torch, pandas, sklearn, yaml
subprocess.run(["bash", "-c", "cat /content/part_* > /content/proj.tar && rm /content/part_*"], check=True)
h = hashlib.sha256(open("/content/proj.tar", "rb").read()).hexdigest()
if h != "$sum": sys.exit(f"checksum mismatch: {h}")
print("checksum ok")
subprocess.run(["bash", "-c", "mkdir -p $R/logs && tar -xf /content/proj.tar -C $R && rm /content/proj.tar"], check=True)
print("torch", torch.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__)
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
EOF
    ;;
  start)
    commit=$(git rev-parse HEAD)$( [ -n "$(git status --porcelain --untracked-files=no)" ] && echo "+dirty" || true)
    # each argument is one chain run in order: a.yaml or a.yaml+b.yaml (b starts after a, whatever a's exit code)
    for chain in "$@"; do
      cmds=""
      for cfg in ${chain//+/ }; do
        [ -f "$cfg" ] || { echo "no such config: $cfg"; exit 1; }
        cmds+="python -m src.train --config $cfg >> logs/$(basename "$cfg" .yaml).log 2>&1; "
      done
      remote_py <<EOF
import os, subprocess
env = {**os.environ, "GIT_COMMIT": "$commit", "PYTHONUNBUFFERED": "1"}
p = subprocess.Popen(["bash", "-c", "$cmds"], cwd="$R", env=env,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
print("started chain $chain as pid", p.pid)
EOF
    done ;;
  status)
    remote_py <<EOF
import glob, subprocess
print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
print(subprocess.run(["bash", "-c", "pgrep -af 'python3? -m [s]rc.train' || echo 'no training process'"], capture_output=True, text=True).stdout.strip())
for f in sorted(glob.glob("$R/logs/*.log")):
    print(f"--- {f}"); print("".join(open(f).readlines()[-6:]), end="")
EOF
    ;;
  pull)
    for run in "$@"; do
      if [ -e "results/metrics/$run" ]; then echo "results/metrics/$run exists locally; not overwriting"; exit 1; fi
      remote_py <<EOF
import subprocess
subprocess.run(["tar", "-cf", "/content/$run.tar", "-C", "$R", "results/metrics/$run"], check=True)
EOF
      colab download -s "$S" "/content/$run.tar" "$tmp/$run.tar"
      tar -xf "$tmp/$run.tar"
      echo "pulled results/metrics/$run"
    done ;;
  stop)
    colab stop -s "$S" ;;
  *)
    echo "unknown command $cmd"; exit 2 ;;
esac
