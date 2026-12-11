"""GPU and CPU stages on Amazon EC2: one instance per attempt of a job, terminated when the attempt ends; spot
instances, whose jobs continue from their checkpoints when one is reclaimed.

A job runs a shell command in the repository at a committed tree:
  1. `run` uploads `git archive HEAD` to s3://BUCKET/code/<commit>.tar.gz (tracked files must be unmodified, so the
     job runs exactly the commit it names; with --worktree the working tree's tracked and untracked files that git
     does not ignore, labelled <commit>+worktree:<digest>), writes the job spec to s3://BUCKET/jobs/<name>/spec.json
     and launches the job's first attempt: an instance of --machine (one type, or a comma-separated candidate list:
     every zone of every candidate is tried, cheapest first) from the Deep Learning Base GPU AMI (Ubuntu 24.04,
     NVIDIA driver; AMI_PARAMETER read at launch), a 200 GB gp3 root volume, the instance profile ROLE (the bucket,
     nothing else), aws/startup.sh as user data, terminated when it shuts down.
     --market spot (the default) asks every availability zone that offers the machine for a one-time spot instance,
     the cheapest zone first, and then for an on-demand one; attempts after the first SPOT_ATTEMPTS are on-demand.
     --market on-demand asks for on-demand instances only.
     No zone with capacity, or no quota left: the job is refused, or with --queue tried again every QUEUE_SECONDS.
  2. aws/startup.sh installs the environment (gcp/requirements-gpu*.txt, Python 3.11 via uv; built once, it is kept
     in s3://BUCKET/cache/ under the digest of the requirements files and unpacked by later instances), fetches the
     public squeeze images from the Hub (and, for jobs that ask, the TROGS-26 images from s3://BUCKET/images/trogs26/),
     copies the job's inputs from s3://BUCKET/<prefix>/ (--prefix, default work) into /work and, on a later attempt,
     the job's checkpoints from s3://BUCKET/jobs/<name>/checkpoint/. It runs the command with TROGS26_WORK=/work under
     the job's hour cap, uploading its log every minute and the checkpoint paths (--checkpoints) about every minute.
  3. It uploads the outputs to s3://BUCKET/<prefix>/, writes status.json next to the spec (the job has ended: rc 0
     done, else failed) and attempts/<n>.json, and shuts the instance down. A spot instance that gets its two-minute
     interruption notice copies the checkpoints once more and writes only attempts/<n>.json: the job is interrupted,
     and `wait` launches its next attempt, which continues from the checkpoints (up to MAX_ATTEMPTS in all; `resume`
     launches one by hand). The job's code makes them resumable: every checkpoint file is replaced atomically or never
     changes once written, and the command, run again, continues from them (trogs26.detect.train,
     trogs26.pagenet.train).

Settings from the environment: TROGS26_AWS_BUCKET (required: the bucket of aws/setup_project.sh), TROGS26_AWS_REGION
(eu-north-1), TROGS26_AWS_PROFILE (the AWS CLI profile; default the CLI's), TROGS26_AWS_ROLE (trogs26-runner) and
TROGS26_AWS_LIMIT_USD (120).

Machines (--machine; AWS Price List, Linux on-demand USD per hour in eu-north-1, 2026-11-25; spot prices are read at
launch, and were 2026-11-25 about 0.98, 0.24 and 0.08 for g6e.4xlarge, g6.2xlarge and m7i.2xlarge):
  g6e.4xlarge   one L40S 48 GB, 16 vCPU, 128 GiB: 3.18666
  g6e.2xlarge   one L40S 48 GB, 8 vCPU, 64 GiB: 2.3782
  g6e.xlarge    one L40S 48 GB, 4 vCPU, 32 GiB: 1.974
  g6.2xlarge    one L4 24 GB, 8 vCPU, 32 GiB: 1.03688 (the L4 machine of launchers/gcp.py's g2-standard-8)
  g6.xlarge     one L4 24 GB, 4 vCPU, 16 GiB: 0.8536
  g5.2xlarge    one A10G 24 GB, 8 vCPU, 32 GiB: 1.2855
  g5.xlarge     one A10G 24 GB, 4 vCPU, 16 GiB: 1.067
  m7i.2xlarge   no GPU, 8 vCPU, 32 GiB: 0.4284
  m7i.8xlarge   no GPU, 32 vCPU, 128 GiB: 1.7136
  c7i.8xlarge   no GPU, 32 vCPU, 64 GiB: 1.56
plus the root volume, 200 GB of gp3 at 0.0836 per GB-month (0.0229 per hour).
The ledger, s3://BUCKET/ledger.jsonl, holds a row per attempt with the price it was launched at (spot: the zone's
price then). `status` sums the attempts' instance time: an ended attempt from its startup script's start to its end
(attempts/<n>.json, or its log's last upload) plus BOOT_HOURS, at its price; a running one is reserved at its hour cap
at the on-demand price (spot prices can rise to it). A job whose hour cap could take the ledger past LIMIT_USD is
refused. Storage, transfer and the billing's own rounding are outside the ledger; the billing console is the truth.

    python launchers/aws.py push [--prefix P] chains/f0/oof/det ...    # local TROGS26_WORK paths -> s3://BUCKET/P/
    python launchers/aws.py run NAME --cmd '...' [--inputs a,b] [--outputs c,d] [--checkpoints e,f] [--hours 4]
                                     [--machine g6e.4xlarge[,g6.2xlarge]] [--market spot|on-demand]
                                     [--no-public-images] [--trogs26-images] [--worktree] [--prefix P] [--queue]
    python launchers/aws.py status [NAME]
    python launchers/aws.py state NAME           # none, open, done, failed or interrupted
    python launchers/aws.py wait NAME ...        # until none is open, relaunching interrupted ones; exit 1 unless all done
    python launchers/aws.py resume NAME [--queue]                       # the next attempt of an interrupted job
    python launchers/aws.py cancel NAME          # end a job for good (failed): its status, then its instance ended
    python launchers/aws.py pull [--prefix P] models/x ...              # s3://BUCKET/P/ -> local TROGS26_WORK
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from gcp import git  # (launchers/ is the script's directory)

REPO = Path(__file__).resolve().parents[1]
BUCKET = os.environ.get('TROGS26_AWS_BUCKET', '')
REGION = os.environ.get('TROGS26_AWS_REGION') or 'eu-north-1'
PROFILE = os.environ.get('TROGS26_AWS_PROFILE', '')
ROLE = os.environ.get('TROGS26_AWS_ROLE') or 'trogs26-runner'
# the owner's 200 USD of credits, less a margin for storage, transfer and billing delay, as the owner set it
LIMIT_USD = float(os.environ.get('TROGS26_AWS_LIMIT_USD') or 120.0)
# machine -> (vCPU, GiB, GPU or None, on-demand USD per hour)
MACHINES = {'g6e.4xlarge': (16, 128, 'L40S 48 GB', 3.18666),
            'g6e.2xlarge': (8, 64, 'L40S 48 GB', 2.37820),
            'g6e.xlarge': (4, 32, 'L40S 48 GB', 1.97400),
            'g6.2xlarge': (8, 32, 'L4 24 GB', 1.03688),
            'g6.xlarge': (4, 16, 'L4 24 GB', 0.85360),
            'g5.2xlarge': (8, 32, 'A10G 24 GB', 1.28550),
            'g5.xlarge': (4, 16, 'A10G 24 GB', 1.06700),
            'm7i.2xlarge': (8, 32, None, 0.42840),
            'm7i.8xlarge': (32, 128, None, 1.71360),
            'c7i.8xlarge': (32, 64, None, 1.56000)}
DISK_GB = 200
DISK_USD_PER_HOUR = DISK_GB * 0.0836 / 730
AMI_PARAMETER = '/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id'
ROOT_DEVICE = '/dev/sda1'  # the AMI's
BOOT_HOURS = 0.05  # instance time before the startup script runs, added to every ended attempt
LEDGER = 'ledger.jsonl'  # in the bucket
QUEUE_SECONDS = 120  # between looks of a queued `run` and of `wait`
SPOT_ATTEMPTS = 3  # attempts that may be spot instances; later ones are on-demand
MAX_ATTEMPTS = 6  # attempts `wait` launches in all
OVERDUE_HOURS = 0.25  # past its hour cap, `wait` terminates an instance its own timers left running
ABSENT = ''  # write_text's expectation that the object does not exist
# errors of RunInstances that another zone or a later try may not have, by code
CAPACITY = {'InsufficientInstanceCapacity', 'InsufficientCapacity', 'InsufficientHostCapacity', 'Unsupported'}
QUOTA = {'VcpuLimitExceeded', 'MaxSpotInstanceCountExceeded', 'InstanceLimitExceeded', 'PendingVerification'}


def machine_list(machine: str) -> list[str]:
    """Comma-separated candidate machine types, each validated against `MACHINES`."""
    items = [m.strip() for m in machine.split(',') if m.strip()]
    unknown = [m for m in items if m not in MACHINES]
    if not items or unknown:
        raise ValueError(f'unknown machine(s) {unknown}; valid: {sorted(MACHINES)}')
    return items


def on_demand(machine: str) -> float:
    """The machine's (or candidate list's worst-case) on-demand price with its root volume, USD per hour."""
    return max(MACHINES[m][3] for m in machine_list(machine)) + DISK_USD_PER_HOUR


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def stamp(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace('Z', '+00:00'))


def aws(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    profile = ['--profile', PROFILE] if PROFILE else []
    return subprocess.run(['aws', *args, '--region', REGION, *profile], text=True, capture_output=True, input=stdin)


def _failed(what: str, result: subprocess.CompletedProcess) -> RuntimeError:
    return RuntimeError(f'{what}: {result.stderr.strip()[-500:]}')


def aws_json(*args: str):
    result = aws(*args, '--output', 'json')
    if result.returncode:
        raise _failed(' '.join(args[:2]), result)
    return json.loads(result.stdout) if result.stdout.strip() else None


def error_code(stderr: str) -> str:
    """The API error code of an AWS CLI error ('' if there is none)."""
    found = re.search(r'\(([A-Za-z.]+)\) when calling', stderr)
    return found.group(1) if found else ''


def s3(path: str) -> str:
    return f's3://{BUCKET}/{path}'


def _missing(result: subprocess.CompletedProcess) -> bool:
    return result.returncode != 0 and any(
        mark in result.stderr for mark in ('NoSuchKey', '(404)', 'Not Found', 'does not exist'))


def read_text(path: str) -> str | None:
    """The bucket object `path`; None if it does not exist."""
    result = aws('s3', 'cp', '--only-show-errors', s3(path), '-')
    if _missing(result):
        return None
    if result.returncode:
        raise _failed(f'reading {path}', result)
    return result.stdout


def read_versioned(path: str) -> tuple[str | None, str]:
    """The object `path` and its ETag (None and ABSENT if it does not exist)."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'object'
        result = aws('s3api', 'get-object', '--bucket', BUCKET, '--key', path, str(target), '--output', 'json')
        if _missing(result):
            return None, ABSENT
        if result.returncode:
            raise _failed(f'reading {path}', result)
        return target.read_text(), json.loads(result.stdout)['ETag']


def write_text(path: str, text: str, expect: str | None = None) -> bool:
    """Write the object `path`; with `expect`, only if it still has that ETag (ABSENT: does not exist), and return
    whether it was written."""
    condition = [] if expect is None else ['--if-none-match', '*'] if expect == ABSENT else ['--if-match', expect]
    with tempfile.TemporaryDirectory() as tmp:
        body = Path(tmp) / 'body'
        body.write_text(text)
        result = aws('s3api', 'put-object', '--bucket', BUCKET, '--key', path, '--body', str(body), *condition,
                     '--output', 'json')
    if result.returncode and expect is not None and error_code(result.stderr) in (
            'PreconditionFailed', 'ConditionalRequestConflict'):
        return False
    if result.returncode:
        raise _failed(f'writing {path}', result)
    return True


def objects(prefix: str, limit: int | None = None) -> list[dict]:
    """The bucket's objects under `prefix` (Key, LastModified, Size), at most `limit`."""
    found = aws_json('s3api', 'list-objects-v2', '--bucket', BUCKET, '--prefix', prefix,
                     *(['--max-items', str(limit)] if limit else []))
    return (found or {}).get('Contents') or []


def exists(path: str) -> bool:
    result = aws('s3api', 'head-object', '--bucket', BUCKET, '--key', path)
    if _missing(result):
        return False
    if result.returncode:
        raise _failed(f'looking for {path}', result)
    return True


def download(path: str, local: Path) -> None:
    """The bucket's file or directory `path` to `local`."""
    if exists(path):
        local.parent.mkdir(parents=True, exist_ok=True)
        result = aws('s3', 'cp', '--only-show-errors', s3(path), str(local))
    elif objects(path + '/', 1):
        local.mkdir(parents=True, exist_ok=True)
        result = aws('s3', 'sync', '--only-show-errors', s3(path), str(local))
    else:
        raise FileNotFoundError(s3(path))
    if result.returncode:
        raise _failed(f'downloading {path}', result)


def upload(local: Path, path: str) -> None:
    """The file or directory `local` to the bucket's `path`, with what symbolic links point to."""
    local = local.resolve()
    result = aws('s3', 'sync' if local.is_dir() else 'cp', '--only-show-errors', str(local), s3(path))
    if result.returncode:
        raise _failed(f'uploading {local}', result)


def work_root() -> Path:
    return Path(os.environ['TROGS26_WORK']).resolve()


def worktree_archive(tmp: Path) -> tuple[Path, str]:
    """The working tree's tracked and untracked files that git does not ignore, as a tar.gz in `tmp`, and its label
    <commit at HEAD>+worktree:<digest of the files> (as launchers/azure.py labels it)."""
    listed = subprocess.run(['git', 'ls-files', '-c', '-o', '--exclude-standard', '-z'], cwd=REPO, check=True,
                            capture_output=True).stdout.decode().split('\0')
    files = sorted(f for f in listed if f and (REPO / f).is_file())
    digest = hashlib.sha256()
    archive = tmp / 'code.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for f in files:
            digest.update(f.encode() + b'\0' + (REPO / f).read_bytes())
            tar.add(REPO / f, arcname=f)
    return archive, f"{git('rev-parse', 'HEAD')}+worktree:{digest.hexdigest()[:12]}"


def upload_code(worktree: bool) -> tuple[str, str]:
    """The code a job runs, archived to the bucket once, as (its label, its object): the commit at HEAD, whose
    tracked files must match it, or with `worktree` the working tree (`worktree_archive`)."""
    with tempfile.TemporaryDirectory() as tmp:
        if worktree:
            archive, label = worktree_archive(Path(tmp))
            target = f'code/{label.replace("+worktree:", "-worktree-")}.tar.gz'
        else:
            if git('status', '--porcelain', '--untracked-files=no'):
                sys.exit('tracked files differ from HEAD: commit before running a job (or --worktree to run the '
                         'working tree)')
            label = git('rev-parse', 'HEAD')
            target = f'code/{label}.tar.gz'
            archive = Path(tmp) / 'code.tar.gz'
            if not exists(target):
                subprocess.run(['git', 'archive', '--format=tar.gz', '-o', str(archive), 'HEAD'], cwd=REPO, check=True)
        if not exists(target):
            upload(archive, target)
    return label, target


def ledger_rows() -> list[dict]:
    return [json.loads(line) for line in (read_text(LEDGER) or '').splitlines() if line]


def append_ledger(row: dict) -> None:
    """Add a row to the ledger: read it, append, and write it back unless another writer came first (then again)."""
    for _ in range(20):
        text, etag = read_versioned(LEDGER)
        if write_text(LEDGER, (text or '') + json.dumps(row) + '\n', etag):
            return
    raise RuntimeError('the ledger kept changing while a row was added')


def job_files() -> tuple[dict[str, dict], dict[tuple[str, int], dict]]:
    """Every job's status.json (written when its command ended) by job, and every attempt's attempts/<n>.json by (job,
    attempt), in one copy of the small files."""
    with tempfile.TemporaryDirectory() as tmp:
        result = aws('s3', 'sync', '--only-show-errors', s3('jobs'), tmp, '--exclude', '*',
                     '--include', '*/status.json', '--include', '*/attempts/*.json')
        if result.returncode:
            raise _failed('reading the jobs', result)
        root = Path(tmp)
        statuses = {p.parent.name: json.loads(p.read_text()) for p in root.glob('*/status.json')}
        notes = {(p.parent.parent.name, int(p.stem)): json.loads(p.read_text()) for p in root.glob('*/attempts/*.json')}
    return statuses, notes


def alive() -> dict[str, dict]:
    """The job instances that are not terminated, by instance id: state, job, attempt, type, zone, launch time."""
    found = aws_json('ec2', 'describe-instances', '--filters', 'Name=tag:trogs26,Values=job',
                     'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down',
                     '--query', 'Reservations[].Instances[].{id: InstanceId, state: State.Name, type: InstanceType, '
                                'zone: Placement.AvailabilityZone, launched: LaunchTime, tags: Tags, '
                                'lifecycle: InstanceLifecycle}') or []
    return {i['id']: {**i, 'tags': {t['Key']: t['Value'] for t in i.get('tags') or []}} for i in found}


def attempt_hours(row: dict, statuses: dict[str, dict], notes: dict[tuple[str, int], dict]) -> float:
    """Instance hours of an ended attempt: its startup script's start to its end plus BOOT_HOURS; without a record of
    its end (its instance vanished), launch to its log's last upload plus two minutes; without a log, its hour cap and
    OVERDUE_HOURS (it may have run until `wait` ended it)."""
    record = notes.get((row['name'], row['attempt']))
    status = statuses.get(row['name'])
    if record is None and status and status.get('attempt') == row['attempt']:
        record = status
    if record:
        return (stamp(record['end']) - stamp(record['start'])).total_seconds() / 3600 + BOOT_HOURS
    log = objects(f"jobs/{row['name']}/log-{row['attempt']}.txt", 1)
    if log:
        end = stamp(log[0]['LastModified']) + dt.timedelta(minutes=2)
        return max(0.0, (end - stamp(row['launched'])).total_seconds() / 3600)
    return row['hours_cap'] + OVERDUE_HOURS


def spent(rows: list[dict], running: dict[str, dict], statuses: dict[str, dict],
          notes: dict[tuple[str, int], dict]) -> tuple[float, float]:
    """(USD spent by the ended attempts of ledger `rows`, USD the running ones may still reach at their caps)."""
    done = open_cap = 0.0
    for row in rows:
        if row['instance'] in running:
            hours = (now() - stamp(row['launched'])).total_seconds() / 3600
            open_cap += max(hours, row['hours_cap']) * row['cap_usd_per_hour']
        else:
            done += attempt_hours(row, statuses, notes) * row['usd_per_hour']
    return done, open_cap


class Refused(Exception):
    """A job the budget cannot take; `running`: other attempts are running, whose ends may make room."""

    def __init__(self, message: str, running: bool):
        super().__init__(message)
        self.running = running


class Busy(Exception):
    """No zone could start the instance now (capacity, or the project's vCPU quota)."""


def check_budget(hours: float, machine: str) -> float:
    """The worst case with a new attempt of `hours` on `machine` (at the on-demand price); refused past LIMIT_USD."""
    running = alive()
    statuses, notes = job_files()
    done, open_cap = spent(ledger_rows(), running, statuses, notes)
    cap = hours * on_demand(machine)
    worst = done + open_cap + cap
    if worst > LIMIT_USD:
        raise Refused(f'spent {done:.2f} + running caps {open_cap:.2f} + this cap {cap:.2f} > {LIMIT_USD} USD',
                      open_cap > 0)
    return worst


def zones(machine: str) -> list[str]:
    """The availability zones that offer `machine` and have a default subnet, with the subnet of each."""
    offered = set(aws_json('ec2', 'describe-instance-type-offerings', '--location-type', 'availability-zone',
                           '--filters', f'Name=instance-type,Values={machine}',
                           '--query', 'InstanceTypeOfferings[].Location') or [])
    subnets = aws_json('ec2', 'describe-subnets', '--filters', 'Name=default-for-az,Values=true',
                       '--query', 'Subnets[].[AvailabilityZone,SubnetId]') or []
    return sorted((zone, subnet) for zone, subnet in subnets if zone in offered)


def spot_prices(machine: str) -> dict[str, float]:
    """The current spot price of `machine` in each zone, USD per hour."""
    found = aws_json('ec2', 'describe-spot-price-history', '--instance-types', machine,
                     '--product-descriptions', 'Linux/UNIX', '--start-time', now().strftime('%Y-%m-%dT%H:%M:%SZ'),
                     '--query', 'SpotPriceHistory[].[AvailabilityZone,SpotPrice]') or []
    return {zone: float(price) for zone, price in found}


def image() -> str:
    found = aws('ssm', 'get-parameter', '--name', AMI_PARAMETER, '--query', 'Parameter.Value', '--output', 'text')
    if found.returncode:
        raise _failed('reading the AMI parameter', found)
    return found.stdout.strip()


def _run_instance(name: str, attempt: int, machine: str, hours: float, market: str, zone: str, subnet: str,
                  ami: str) -> subprocess.CompletedProcess:
    tags = {'trogs26': 'job', 'job': name, 'attempt': str(attempt), 'bucket': BUCKET, 'hours': f'{hours:g}',
            'Name': f'trogs26-{name}-a{attempt}'}
    listed = [{'Key': k, 'Value': v} for k, v in tags.items()]
    spot = (['--instance-market-options', json.dumps({'MarketType': 'spot', 'SpotOptions': {
        'SpotInstanceType': 'one-time', 'InstanceInterruptionBehavior': 'terminate'}})] if market == 'spot' else [])
    return aws('ec2', 'run-instances', '--count', '1', '--image-id', ami, '--instance-type', machine,
               '--subnet-id', subnet, '--iam-instance-profile', f'Name={ROLE}',
               '--instance-initiated-shutdown-behavior', 'terminate',
               '--metadata-options', 'HttpTokens=required,HttpEndpoint=enabled,InstanceMetadataTags=enabled',
               '--block-device-mappings', json.dumps([{'DeviceName': ROOT_DEVICE, 'Ebs': {
                   'VolumeSize': DISK_GB, 'VolumeType': 'gp3', 'DeleteOnTermination': True}}]),
               '--tag-specifications', json.dumps([{'ResourceType': 'instance', 'Tags': listed},
                                                   {'ResourceType': 'volume', 'Tags': listed}]),
               *spot, '--user-data', f'file://{REPO}/aws/startup.sh',
               '--query', 'Instances[0].InstanceId', '--output', 'text')


def launch(name: str, job: dict, attempt: int) -> dict:
    """Launch attempt `attempt` of job `name` (spec `job`): across all candidate machine(s) & zones, cheapest first,
    in spot while the job is spot and `attempt` <= its spot attempts, then on-demand."""
    candidates, hours = machine_list(job['machine']), job['hours']
    ami = image()
    by_machine = {m: zones(m) for m in candidates}
    if job['market'] == 'spot' and attempt <= job['spot_attempts']:
        markets = ['spot', 'on-demand']
    else:
        markets = ['on-demand']
    failures = []
    for market in markets:
        options = []
        for m in candidates:
            prices = spot_prices(m) if market == 'spot' else {}
            for zone, subnet in by_machine[m]:
                rate = prices.get(zone, math.inf) if market == 'spot' else MACHINES[m][3]
                options.append((rate, m, zone, subnet, prices))
        for rate, m, zone, subnet, prices in sorted(options, key=lambda item: item[0]):
            created = _run_instance(name, attempt, m, hours, market, zone, subnet, ami)
            if created.returncode == 0:
                actual_rate = prices[zone] if market == 'spot' and zone in prices else MACHINES[m][3]
                row = {'name': name, 'attempt': attempt, 'instance': created.stdout.strip(), 'zone': zone,
                       'machine': m, 'market': market, 'ami': ami, 'commit': job['commit'],
                       'launched': now().isoformat(timespec='seconds'), 'hours_cap': hours,
                       'usd_per_hour': round(actual_rate + DISK_USD_PER_HOUR, 4),
                       'cap_usd_per_hour': round(MACHINES[m][3] + DISK_USD_PER_HOUR, 4)}
                try:
                    append_ledger(row)
                except Exception:
                    aws('ec2', 'terminate-instances', '--instance-ids', row['instance'])
                    raise
                return row
            code = error_code(created.stderr)
            failures.append(f'{market} {m} {zone}: {code or created.stderr.strip()[-200:]}')
            if code in QUOTA:
                break
            if code not in CAPACITY:
                raise RuntimeError(f'{market} {m} {zone}: {created.stderr.strip()[-500:]}')
    raise Busy('; '.join(failures))


def start(name: str, job: dict, attempt: int, queue: bool) -> dict:
    """Launch an attempt once the budget takes it and a zone has room; refused (exit), or with `queue` tried again
    every QUEUE_SECONDS while running attempts or capacity may make room."""
    while True:
        try:
            worst = check_budget(job['hours'], job['machine'])
            row = launch(name, job, attempt)
            print(f"{name} attempt {attempt}: {row['market']} {row['machine']} in {row['zone']} ({row['instance']}), "
                  f"{row['usd_per_hour']:.3f} USD/h; worst case with it {worst:.2f} of {LIMIT_USD} USD", flush=True)
            return row
        except Refused as refused:
            if not refused.running or not queue:
                sys.exit(f'refused: {refused}')
            why = str(refused)
        except Busy as busy:
            if not queue:
                sys.exit(f'refused: {busy}')
            why = str(busy)
        print(f'{dt.datetime.now():%H:%M} {name} waits: {why}', flush=True)
        time.sleep(QUEUE_SECONDS)


def run(name: str, cmd: str, inputs: list[str], outputs: list[str], checkpoints: list[str], hours: float,
        machine: str, market: str, public_images: bool, trogs26_images: bool, worktree: bool = False,
        prefix: str = 'work', queue: bool = False) -> None:
    """Write a job's spec and launch its first attempt (`start`); refused if the name is in the ledger."""
    if any(row['name'] == name for row in ledger_rows()):
        sys.exit(f'job {name} exists in the ledger')
    commit, code = upload_code(worktree)
    job = {'name': name, 'commit': commit, 'code': code, 'prefix': prefix, 'cmd': cmd, 'inputs': inputs,
           'outputs': outputs, 'checkpoints': checkpoints, 'public_images': public_images,
           'trogs26_images': trogs26_images, 'hours': hours, 'machine': machine, 'market': market,
           'spot_attempts': SPOT_ATTEMPTS}
    write_text(f'jobs/{name}/spec.json', json.dumps(job, indent=1))
    start(name, job, 1, queue)


def job_state(name: str, rows: list[dict], running: dict[str, dict], statuses: dict[str, dict]) -> str:
    """'none' (not in the ledger `rows`), 'done' or 'failed' (its status.json: rc 0 or not), 'open' (its last
    attempt's instance is in `running`), or 'interrupted' (it ended without a status: reclaimed, or lost). `running`
    must be read before `statuses`: an attempt writes its status before its instance ends."""
    attempts = [row for row in rows if row['name'] == name]
    if not attempts:
        return 'none'
    if name in statuses:
        return 'done' if statuses[name]['rc'] == 0 else 'failed'
    return 'open' if attempts[-1]['instance'] in running else 'interrupted'


def why_ended(name: str, attempt: int, notes: dict[tuple[str, int], dict]) -> str:
    note = notes.get((name, attempt))
    return note['reason'] if note else 'no record of its end (lost, or reclaimed without notice)'


def look() -> tuple[list[dict], dict[str, dict], dict[str, dict], dict[tuple[str, int], dict]]:
    """The ledger, the running instances, then the statuses and attempt records (in that order: `job_state`)."""
    rows, running = ledger_rows(), alive()
    statuses, notes = job_files()
    return rows, running, statuses, notes


def end_overdue(rows: list[dict], running: dict[str, dict]) -> None:
    """Terminate the instances running OVERDUE_HOURS past their attempt's hour cap (their own timers failed)."""
    for row in rows:
        if row['instance'] in running and (now() - stamp(row['launched'])).total_seconds() / 3600 > (
                row['hours_cap'] + OVERDUE_HOURS):
            print(f"{row['name']} attempt {row['attempt']}: past its cap, terminating {row['instance']}", flush=True)
            aws('ec2', 'terminate-instances', '--instance-ids', row['instance'])


def resume(name: str, queue: bool) -> None:
    """Launch the next attempt of job `name`, which must be interrupted."""
    rows, running, statuses, notes = look()
    state = job_state(name, rows, running, statuses)
    if state != 'interrupted':
        sys.exit(f'{name} is {state}, not interrupted')
    spec = json.loads(read_text(f'jobs/{name}/spec.json') or 'null')
    if spec is None:
        sys.exit(f'{name} has no spec')
    start(name, spec, sum(row['name'] == name for row in rows) + 1, queue)


def cancel(name: str) -> None:
    """End job `name` for good: write its status (rc 130, phase 'cancelled': failed), then terminate its instance.
    In that order, `wait` never takes the ended instance for an interruption; an instance ended by hand would be."""
    rows, running, statuses, _ = look()
    attempts = [row for row in rows if row['name'] == name]
    if not attempts:
        sys.exit(f'{name} is not in the ledger')
    if name in statuses:
        sys.exit(f"{name} has ended (rc {statuses[name]['rc']})")
    last = attempts[-1]
    write_text(f'jobs/{name}/status.json', json.dumps({
        'job': name, 'attempt': last['attempt'], 'instance': last['instance'], 'zone': last['zone'],
        'market': last['market'], 'start': last['launched'], 'end': now().isoformat(timespec='seconds'), 'rc': 130,
        'phase': 'cancelled', 'reason': 'cancelled'}) + '\n')
    if last['instance'] in running:
        result = aws('ec2', 'terminate-instances', '--instance-ids', last['instance'])
        if result.returncode:
            raise _failed(f"terminating {last['instance']}", result)
    print(f"{name}: cancelled (attempt {last['attempt']}, {last['instance']})")


def wait_jobs(names: list[str]) -> None:
    """Return when none of the jobs `names` is open, launching the next attempt of each that is interrupted (up to
    MAX_ATTEMPTS, when the budget takes it and a zone has room), looking every QUEUE_SECONDS; exit 1 unless all are
    done."""
    seen: dict[str, str] = {}
    while True:
        rows, running, statuses, notes = look()
        end_overdue(rows, running)
        states = {name: job_state(name, rows, running, statuses) for name in names}
        waiting = False
        for name, state in states.items():
            attempts = sum(row['name'] == name for row in rows)
            if state == 'interrupted' and attempts < MAX_ATTEMPTS:
                if read_text(f'jobs/{name}/status.json') is not None:
                    continue  # it ended between the looks; the next look reads its status
                print(f"{dt.datetime.now():%H:%M} {name} attempt {attempts}: {why_ended(name, attempts, notes)}",
                      flush=True)
                spec = json.loads(read_text(f'jobs/{name}/spec.json') or 'null')
                try:
                    check_budget(spec['hours'], spec['machine'])
                    row = launch(name, spec, attempts + 1)
                    print(f"{name} attempt {row['attempt']}: {row['market']} in {row['zone']} ({row['instance']})",
                          flush=True)
                    states[name] = 'open'
                except Refused as refused:
                    if not refused.running:
                        sys.exit(f'{name} cannot go on: {refused}')
                    print(f'{name} waits: {refused}', flush=True)
                    waiting = True
                except Busy as busy:
                    print(f'{name} waits: {busy}', flush=True)
                    waiting = True
        for name, state in states.items():
            if seen.get(name) != state:
                print(f'{dt.datetime.now():%H:%M} {name}: {state}', flush=True)
        seen = states
        if 'open' not in states.values() and not waiting:
            break
        time.sleep(QUEUE_SECONDS)
    for name, state in states.items():
        if state == 'interrupted':
            print(f'{name}: interrupted {MAX_ATTEMPTS} times (`resume` launches another attempt)')
    if any(state != 'done' for state in states.values()):
        sys.exit(1)


def status(name: str | None) -> None:
    rows, running, statuses, notes = look()
    for instance in running.values():
        tags = instance['tags']
        print(f"instance {instance['id']} {instance['state']:13s} {tags.get('job')} attempt {tags.get('attempt')} "
              f"{instance['type']} {instance.get('lifecycle') or 'on-demand'} {instance['zone']} since "
              f"{instance['launched']}")
    if not running:
        print('no job instances')
    for row in rows:
        if name and row['name'] != name:
            continue
        if row['instance'] in running:
            hours, what = (now() - stamp(row['launched'])).total_seconds() / 3600, 'running'
        else:
            hours = attempt_hours(row, statuses, notes)
            what = 'ended: ' + why_ended(row['name'], row['attempt'], notes)
        print(f"{row['name']:24s} {row['attempt']} {row['market']:9s} {hours:6.2f} h "
              f"{hours * row['usd_per_hour']:7.2f} USD  {what}")
        final = statuses.get(row['name'])
        if final and final.get('attempt') == row['attempt']:
            print(f"{'':26s}status: rc {final['rc']}, phase {final['phase']}")
    done, open_cap = spent(rows, running, statuses, notes)
    print(f'ended attempts {done:.2f} USD; running attempts at most {open_cap:.2f} USD more; limit {LIMIT_USD}')


def push(paths: list[str], prefix: str = 'work') -> None:
    root = work_root()
    for p in paths:
        upload(root / p, f'{prefix}/{p}')


def pull(paths: list[str], prefix: str = 'work') -> None:
    root = work_root()
    for p in paths:
        download(f'{prefix}/{p}', root / p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='action', required=True)
    p_run = sub.add_parser('run')
    p_run.add_argument('name')
    p_run.add_argument('--cmd', required=True)
    p_run.add_argument('--inputs', default='')
    p_run.add_argument('--outputs', default='')
    p_run.add_argument('--checkpoints', default='',
                       help='work-tree paths copied to the bucket while the job runs and back on a later attempt')
    p_run.add_argument('--hours', type=float, default=4.0, help='the hour cap of each attempt')
    p_run.add_argument('--machine', default='g6.2xlarge',
                       help='machine type or comma-separated candidate list from ' + ','.join(sorted(MACHINES)))
    p_run.add_argument('--market', choices=('spot', 'on-demand'), default='spot')
    p_run.add_argument('--no-public-images', action='store_true')
    p_run.add_argument('--trogs26-images', action='store_true')
    p_run.add_argument('--worktree', action='store_true', help='run the working tree instead of HEAD')
    p_run.add_argument('--queue', action='store_true',
                       help='wait for capacity, quota or budget that running jobs hold, instead of refusing')
    p_status = sub.add_parser('status')
    p_status.add_argument('name', nargs='?')
    sub.add_parser('state').add_argument('name')
    sub.add_parser('wait').add_argument('names', nargs='+')
    p_resume = sub.add_parser('resume')
    p_resume.add_argument('name')
    p_resume.add_argument('--queue', action='store_true')
    sub.add_parser('cancel').add_argument('name')
    copies = [sub.add_parser(action) for action in ('push', 'pull')]
    for p in copies:
        p.add_argument('paths', nargs='+')
    for p in (p_run, *copies):
        p.add_argument('--prefix', default='work', help='the bucket directory of the work tree (default work)')
    args = parser.parse_args()
    if not BUCKET:
        sys.exit('set TROGS26_AWS_BUCKET (the bucket of aws/setup_project.sh)')
    split = lambda s: [x for x in s.split(',') if x]  # noqa: E731
    if args.action == 'run':
        run(args.name, args.cmd, split(args.inputs), split(args.outputs), split(args.checkpoints), args.hours,
            args.machine, args.market, not args.no_public_images, args.trogs26_images, args.worktree, args.prefix,
            args.queue)
    elif args.action == 'status':
        status(args.name)
    elif args.action == 'state':
        rows, running, statuses, _ = look()
        print(job_state(args.name, rows, running, statuses))
    elif args.action == 'wait':
        wait_jobs(args.names)
    elif args.action == 'resume':
        resume(args.name, args.queue)
    elif args.action == 'cancel':
        cancel(args.name)
    elif args.action == 'push':
        push(args.paths, args.prefix)
    else:
        pull(args.paths, args.prefix)


if __name__ == '__main__':
    main()
