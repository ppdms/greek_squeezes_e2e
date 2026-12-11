#!/bin/bash
# User data of a trogs26 job instance (launchers/aws.py): one attempt of a job. As gcp/startup.sh: environment, code,
# images, inputs, the job's command, outputs, status; then the instance shuts down, which terminates it. Everything
# goes to s3://$BUCKET/jobs/$JOB/; a failed command's outputs, whatever exists of them, to jobs/$JOB/salvage/. Besides:
#   * Checkpoints (the spec's `checkpoints`, work-tree paths). A later attempt first copies them back from
#     jobs/$JOB/checkpoint/. While the command runs they are copied there every CHECKPOINT_SECONDS, one path after
#     another in the spec's order: a file when its inode, size or mtime changed, a directory with `aws s3 sync`
#     without the files whose names hold `.partial`. The job's code writes them atomically and resumes from them.
#   * A spot interruption notice (instance metadata spot/instance-action, two minutes ahead) stops the copying,
#     copies the checkpoints once more and writes jobs/$JOB/attempts/$ATTEMPT.json ("spot interruption") but no
#     status: `launchers/aws.py wait` launches the next attempt.
#   * The command runs under the attempt's hour cap (the instance's tag `hours`) less the time already spent and ten
#     minutes for the outputs (timeout: rc 124); the instance shuts down ten minutes after the cap whatever happens.
#   * The environment (gcp/requirements-gpu.txt and -nodeps.txt, Python 3.11 via uv, /venv and /opt/uv-python) is
#     built by the first instance and kept in s3://$BUCKET/cache/venv-<digest of the two files>.tar.zst; later
#     instances unpack it instead (it is built again if there is none or it does not unpack, or zstd is missing).
# The log goes to jobs/$JOB/log-$ATTEMPT.txt every minute. An attempt whose command ended (any rc), or whose setup
# failed, writes jobs/$JOB/status.json, which ends the job, and attempts/$ATTEMPT.json.
set -uo pipefail
[ -f /var/trogs26-started ] && exit 0
touch /var/trogs26-started
CHECKPOINT_SECONDS=60

IMDS=http://169.254.169.254/latest
md() {
    curl -sf -H "X-aws-ec2-metadata-token: $(curl -sf -X PUT "$IMDS/api/token" \
        -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')" "$IMDS/meta-data/$1"
}
JOB=$(md tags/instance/job)
BUCKET=$(md tags/instance/bucket)
ATTEMPT=$(md tags/instance/attempt)
HOURS=$(md tags/instance/hours)
INSTANCE=$(md instance-id)
ZONE=$(md placement/availability-zone)
MARKET=$(md instance-life-cycle)
CAP_MIN=$(python3 -c 'import sys; print(int(float(sys.argv[1]) * 60))' "$HOURS")
shutdown -h +$((CAP_MIN + 10))
export AWS_DEFAULT_REGION=$(md placement/region) HOME=/root PATH=/root/.local/bin:/usr/local/bin:$PATH
J=s3://$BUCKET/jobs/$JOB
LOG=/var/log/trogs26-job.log
exec > >(tee -a "$LOG") 2>&1
START=$(date -u +%FT%TZ)
START_S=$(date +%s)
echo "== $JOB attempt $ATTEMPT on $INSTANCE ($MARKET, $ZONE), cap $HOURS h"
if ! command -v aws >/dev/null; then
    curl -sSfL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscli.zip &&
        python3 -m zipfile -e /tmp/awscli.zip /tmp/awscli && chmod -R +x /tmp/awscli/aws && /tmp/awscli/aws/install ||
        shutdown -h now
fi
(while sleep 60; do aws s3 cp --only-show-errors "$LOG" "$J/log-$ATTEMPT.txt"; done) &
LOOPS=$!

spec() { python3 -c "import json,sys; v=json.load(open('/tmp/spec.json'))[sys.argv[1]]; print(' '.join(v) if isinstance(v, list) else v)" "$1"; }

fetch() {  # the bucket's file or directory $1 to $2; fails if neither exists
    mkdir -p "$(dirname "$2")"
    aws s3 cp --only-show-errors "$1" "$2" 2>/dev/null && return 0
    aws s3 sync --only-show-errors "$1" "$2" && [ -d "$2" ]
}

put() {  # the work tree's file or directory $1 to the bucket's $2; 98 if it does not exist
    if [ -d "$1" ]; then aws s3 sync --only-show-errors "$1" "$2"
    elif [ -f "$1" ]; then aws s3 cp --only-show-errors "$1" "$2"
    else echo "missing $1"; return 98; fi
}

CHECKPOINTS=()
STAMPS=/var/trogs26-checkpoints
checkpoint() {  # one pass over the checkpoint paths, in order
    local p key now
    for p in "${CHECKPOINTS[@]}"; do
        if [ -f "/work/$p" ]; then
            key=$STAMPS/${p//\//%}
            now=$(stat -c '%i %s %Y' "/work/$p")
            [ "$(cat "$key" 2>/dev/null)" = "$now" ] && continue
            aws s3 cp --only-show-errors "/work/$p" "$J/checkpoint/$p" && echo "$now" > "$key"
        elif [ -d "/work/$p" ]; then
            aws s3 sync --only-show-errors --exclude '*.partial*' "/work/$p" "$J/checkpoint/$p"
        fi
    done
}

stop_loops() {  # the background copies, and whatever copy they are in the middle of
    local pid
    for pid in ${LOOPS:-} ${COPIER:-}; do pkill -P "$pid"; kill "$pid"; done 2>/dev/null
}

note() {  # this attempt's end: rc, phase, reason
    printf '{"job": "%s", "attempt": %s, "instance": "%s", "zone": "%s", "market": "%s", "start": "%s", "end": "%s", "rc": %s, "phase": "%s", "reason": "%s"}\n' \
        "$JOB" "$ATTEMPT" "$INSTANCE" "$ZONE" "$MARKET" "$START" "$(date -u +%FT%TZ)" "$1" "$2" "$3"
}

finish() {
    local rc=$1 phase=$2 p
    mkdir /var/trogs26-ending 2>/dev/null || { sleep 600; exit 0; }  # a spot interruption is ending the attempt
    stop_loops
    if [ "$rc" = 0 ]; then
        for p in $(spec outputs); do put "/work/$p" "s3://$BUCKET/$PREFIX/$p" || rc=$(($? == 98 ? 98 : 97)); done
    elif [ "$phase" = command ]; then
        for p in $(spec outputs); do [ -e "/work/$p" ] && put "/work/$p" "$J/salvage/$p"; done
    fi
    note "$rc" "$phase" finished | aws s3 cp - "$J/attempts/$ATTEMPT.json"
    note "$rc" "$phase" finished | aws s3 cp - "$J/status.json"
    aws s3 cp --only-show-errors "$LOG" "$J/log-$ATTEMPT.txt"
    shutdown -h now
    exit 0
}

watch_spot() {  # in the background: on the interruption notice, signal trainer, flush checkpoint and attempt record
    until md spot/instance-action >/dev/null; do sleep 5; done
    mkdir /var/trogs26-ending 2>/dev/null || return 0  # the attempt is ending already
    echo "== spot interruption notice $(date -u +%T): $(md spot/instance-action)"
    touch /var/trogs26-spot-interrupt
    if [ -f /var/trogs26-usr1.pid ]; then
        local tpid waited=0
        tpid=$(cat /var/trogs26-usr1.pid 2>/dev/null || true)
        if [ -n "$tpid" ] && kill -0 "$tpid" 2>/dev/null; then
            echo "== signalling trainer pid $tpid (SIGUSR1), waiting up to 45s for checkpoint flush"
            kill -USR1 "$tpid" 2>/dev/null || true
            while [ "$waited" -lt 45 ] && kill -0 "$tpid" 2>/dev/null; do
                sleep 1
                waited=$((waited + 1))
            done
            echo "== trainer flush wait done (${waited}s)"
        fi
    fi
    stop_loops
    checkpoint
    note null interrupted "spot interruption" | aws s3 cp - "$J/attempts/$ATTEMPT.json"
    aws s3 cp --only-show-errors "$LOG" "$J/log-$ATTEMPT.txt"
}

step() { local phase=$1; shift; echo "== $phase $(date -u +%T)"; "$@" || finish $? "$phase"; }

step spec aws s3 cp --only-show-errors "$J/spec.json" /tmp/spec.json
COMMIT=$(spec commit)
CODE=$(spec code)
PREFIX=$(spec prefix)
read -ra CHECKPOINTS <<< "$(spec checkpoints)"
mkdir -p /repo /work/images /data "$STAMPS"
step code bash -c "aws s3 cp --only-show-errors 's3://$BUCKET/$CODE' - | tar -xz -C /repo"
export UV_PYTHON_INSTALL_DIR=/opt/uv-python
VENV_HASH=$(cat /repo/gcp/requirements-gpu.txt /repo/gcp/requirements-gpu-nodeps.txt | sha256sum | cut -c1-12)
VENV_OBJ="s3://$BUCKET/cache/venv-${VENV_HASH}.tar.zst"
VENV_READY=0
if ! command -v zstd >/dev/null 2>&1; then
    (apt-get -qq update && apt-get -qq install -y zstd) >/dev/null 2>&1 || true
fi
if command -v zstd >/dev/null 2>&1 && aws s3api head-object --bucket "$BUCKET" --key "cache/venv-${VENV_HASH}.tar.zst" >/dev/null 2>&1; then
    echo "== venv cache hit $VENV_HASH $(date -u +%T)"
    if aws s3 cp --only-show-errors "$VENV_OBJ" - | zstd -d -T0 | tar -x -C / && [ -x /venv/bin/python ]; then
        VENV_READY=1
    else
        echo "== venv cache unpack failed, falling back to uv"
        rm -rf /venv /opt/uv-python
    fi
fi
step uv bash -c 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
if [ "$VENV_READY" != 1 ]; then
    step venv uv venv /venv --python 3.11
    source /venv/bin/activate
    step deps uv pip install -r /repo/gcp/requirements-gpu.txt
    step deps_nodeps uv pip install --no-deps -r /repo/gcp/requirements-gpu-nodeps.txt
    if command -v zstd >/dev/null 2>&1; then
        echo "== venv cache pack & upload $VENV_HASH $(date -u +%T)"
        if tar -cf - -C / opt/uv-python venv | zstd -3 -T0 -o /tmp/venv.tar.zst; then
            aws s3 cp --only-show-errors /tmp/venv.tar.zst "$VENV_OBJ" || true
            rm -f /tmp/venv.tar.zst
        fi
    fi
else
    source /venv/bin/activate
fi
step package uv pip install --no-deps -e /repo
command -v nvidia-smi >/dev/null && nvidia-smi
if [ "$(spec public_images)" = True ]; then
    step public_images hf download papadimas/trogs-greek-squeezes --repo-type dataset --include 'data/*/*.png' \
        --local-dir /data/public
    find /data/public/data -name '*.png' -exec ln -sf {} /work/images/ \;
fi
if [ "$(spec trogs26_images)" = True ]; then
    step trogs26_images aws s3 cp --only-show-errors --recursive "s3://$BUCKET/images/trogs26/" /work/images/
fi
for p in $(spec inputs); do step "input $p" fetch "s3://$BUCKET/$PREFIX/$p" "/work/$p"; done
if [ "$ATTEMPT" -gt 1 ]; then
    for p in "${CHECKPOINTS[@]}"; do fetch "$J/checkpoint/$p" "/work/$p" && echo "restored $p"; done
fi
cd /repo
export TROGS26_WORK=/work TROGS26_COMMIT=$COMMIT MPLBACKEND=Agg PYTHONUNBUFFERED=1
LEFT=$((CAP_MIN * 60 - ($(date +%s) - START_S) - 600))
[ "$LEFT" -gt 60 ] || finish 124 cap
if [ ${#CHECKPOINTS[@]} -gt 0 ]; then
    (while sleep "$CHECKPOINT_SECONDS"; do checkpoint; done) &
    COPIER=$!
fi
[ "$MARKET" = spot ] && watch_spot &
echo "== command $(date -u +%T), $((LEFT / 60)) min left of the cap"
timeout --kill-after=120 "$LEFT" bash -c "$(spec cmd)"
finish $? command
