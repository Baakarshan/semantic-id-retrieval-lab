"""Back up this run's aggregate artefacts, verify the remote tree, then stop its instance."""
import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import socket
import stat
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cfstudy.report import KEYS, COMPARISONS, OUT, load_panel
from recstudy.data import read, rows, write

CONFIG = Path('/root/.config/cf-exposure')
INSTANCE = 'uhost-1yoa1jb06vta'
REGION = 'cn-sh2'
ZONE = 'cn-sh2-02'
REPO = 'git@github.com:Baakarshan/recsys-experiments.git'
REF = 'refs/heads/results/20261209-cf-exposure'
LOG = Path('work/cf/finish')
SUMMARY = Path('experiments/cf-exposure/summary.json')
ASSETS = (SUMMARY, OUT, Path('experiments/upstream-gate.json'), Path('experiments/data_summary.json'),
          Path('experiments/cf/sasrec.json'), Path('experiments/cf/acceptance.json'),
          *(Path('figures/cf-exposure') / f'{name}.{fmt}' for name in ('pipeline','policies','popularity')
            for fmt in ('png','pdf','svg')))
REQUEST_KEYS = {'Action','Region','Zone','UHostId','PublicKey','Signature'}


class Blocked(RuntimeError):
    """A protocol/configuration mismatch requires review before shutdown."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(phase, **values):
    state = dict(phase=phase,updated=time.time(),**values)
    write(LOG/'status.json',state)
    with (LOG/'events.jsonl').open('a') as f:
        f.write(json.dumps(state)+'\n')
        f.flush()
        os.fsync(f.fileno())
    print(phase,flush=True)


def validate_binding(binding, hostname, local_ips, hostkey):
    ip = binding.get('private_ipv4','')
    if (binding.get('instance_id') != INSTANCE or not ipaddress.ip_address(ip).is_private
            or binding.get('ssh_host_key_sha256') != sha(hostkey)
            or ip not in local_ips and hostname != ip.replace('.','-')):
        raise Blocked('Instance binding differs from the provider identity registered at setup')


def config():
    for name in ('stop.json','backup_key','instance.json','known_hosts'):
        path = CONFIG/name
        s = path.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & (0o022 if name=='known_hosts' else 0o077):
            raise Blocked(f'Unexpected owner, mode or type for {name}')
    signed = read(CONFIG/'stop.json')
    if (set(signed) not in (REQUEST_KEYS, REQUEST_KEYS | {'ProjectId'})
        or (signed['Action'],signed['UHostId'],signed['Region'],signed['Zone'])
                != ('StopCompShareInstance',INSTANCE,REGION,ZONE)
        or not signed['PublicKey'] or not re.fullmatch('[A-Fa-f0-9]{40,64}',signed['Signature'])):
        raise Blocked('Stop request must match this single instance')
    ips = subprocess.check_output(['hostname','-I'],text=True).split()
    validate_binding(read(CONFIG/'instance.json'),socket.gethostname(),ips,
                     Path('/etc/ssh/ssh_host_ed25519_key.pub').read_bytes())
    return signed


def validate_complete():
    data = read(SUMMARY)
    tests = rows('work/data/test.jsonl')
    names = {f'{a}-{s}' for a,s in KEYS}
    accept = read('experiments/cf/acceptance.json')
    upstream = read('experiments/upstream-gate.json')
    if (accept.get('passed') is not True or accept['CC'] != 0 or accept['steps'] != 100
            or upstream.get('passed') is not True or data['upstream'] != upstream
            or data['data_protocol'] != read('experiments/data_summary.json')
            or data['cf_protocol'] != read('experiments/cf/sasrec.json')
            or data['cc'] != 0 or data['width'] != 20 or not tests or len(tests) != data['requests']
            or set(data['inputs']) != names or set(data['training'])!=names
            or set(data['comparisons']) != {f'{a} minus {b}' for a,b in COMPARISONS}):
        raise Blocked('Incomplete or inconsistent gates, evaluation matrix or summary')
    for arm,seed in KEYS:
        key = f'{arm}-{seed}'
        identity = data['inputs'][key]
        trained = read(Path('work/cf/runs')/key/'trained.json')
        if (trained != data['training'][key] or trained['smoke'] or trained['weights_sha256'] != identity['weights']
                or str(seed) not in data['arms'][arm]['seeds'] or identity['shards'] < 1
                or (not arm.startswith('sft-') and trained['steps'] != 400)):
            raise Blocked(f'Incomplete formal training at {key}')
        _, verified = load_panel(arm,seed,tests,data['catalogue'],identity['shards'])
        if verified != identity:
            raise Blocked(f'Wrong frozen checkpoint or data in {key}')
    project = Path.cwd().resolve()
    files = {}
    for path in ASSETS:
        if path.resolve() != project/path or not path.is_file() or path.stat().st_size == 0:
            raise Blocked(f'Missing or linked report artefact {path}')
        files[str(path)] = path.read_bytes()
    for name in ('pipeline','policies','popularity'):
        if f'{name}.svg' not in files[str(OUT)].decode():
            raise Blocked('Incomplete report figures')
    return files


def git(args, cwd, env, **kwargs):
    return subprocess.run(['git',*args],cwd=cwd,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,check=True,timeout=120,**kwargs).stdout


def ssh_environment(host,port):
    ssh = ['ssh','-F','/dev/null','-i',str(CONFIG/'backup_key'),'-p',str(port),
           '-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','IdentitiesOnly=yes',
           '-o','ConnectTimeout=10','-o',f'Hostname={host}','-o','HostKeyAlias=github.com',
           '-o',f'UserKnownHostsFile={CONFIG}/known_hosts']
    return {**os.environ,'GIT_SSH_COMMAND':shlex.join(ssh),'GIT_TERMINAL_PROMPT':'0',
            'GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':'/dev/null','GIT_NO_REPLACE_OBJECTS':'1'}


def accessible():
    for host,port in [('github.com',22),('ssh.github.com',443)]:
        env=ssh_environment(host,port)
        try:
            if git(['ls-remote','--exit-code',REPO,'HEAD'],None,env):
                return env
        except (subprocess.SubprocessError,OSError):
            continue
    raise ConnectionError('Private Git backup remote unreachable')


def remote_head(repo,ref,cwd,env):
    output=git(['ls-remote','--refs',repo,ref],cwd,env).decode().splitlines()
    if not output:
        return None
    sha1,name=output[0].split()
    if len(output)!=1 or name!=ref or not re.fullmatch('[0-9a-f]{40,64}',sha1):
        raise Blocked('Unexpected backup ref')
    return sha1


def backup(files,repo,ref,env):
    with tempfile.TemporaryDirectory() as d:
        stage=Path(d)/'stage'
        git(['init','-q',str(stage)],None,env)
        head=remote_head(repo,ref,stage,env)
        if head is None:
            for name,content in files.items():
                p=stage/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(content)
            git(['add','--',*files],stage,env)
            git(['-c','user.name=Run backup','-c','user.email=backup@localhost','-c','commit.gpgSign=false',
                 'commit','-qm','Verified CF exposure experiment aggregates'],stage,env)
            head=git(['rev-parse','HEAD'],stage,env).decode().strip()
            git(['push',repo,f'HEAD:{ref}'],stage,env)
        # Independent empty repository forces object retrieval from the remote.
        verify=Path(d)/'readback'
        git(['init','-q',str(verify)],None,env)
        git(['fetch','-q','--depth=1',repo,ref],verify,env)
        verified=git(['rev-parse','FETCH_HEAD'],verify,env).decode().strip()
        names=set(git(['ls-tree','-rz','--name-only',verified],verify,env).decode().rstrip('\0').split('\0'))
        if names!=set(files) or verified!=head:
            raise Blocked('Existing backup branch has a different tree or commit')
        for name,payload in files.items():
            if sha(git(['show',f'{verified}:{name}'],verify,env)) != sha(payload):
                raise Blocked(f'Backup readback differs for {name}')
        if remote_head(repo,ref,verify,env)!=verified:
            raise Blocked('Backup ref changed during verification')
        return verified


def stop(signed):
    req=Request('https://api.compshare.cn',data=urlencode(signed).encode(),method='POST')
    with build_opener(NoRedirect()).open(req,timeout=25) as reply:
        rc=json.load(reply).get('RetCode')
    if rc != 0:
        raise ConnectionError(f'CompShare stop failed with code {rc}')


def finish(backup_only=False):
    LOG.mkdir(parents=True,exist_ok=True)
    with (LOG/'lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (LOG/'stop-accepted.json').is_file():
            print('Stop already accepted for this run',flush=True)
            return
        config()
        record('verify-results')
        files = validate_complete()
        digests = {name:sha(value) for name,value in files.items()}
        for attempt in range(1,2**31):
            try:
                env = accessible()
                record('backup-readback',attempt=attempt)
                commit=backup(files,REPO,REF,env)
                receipt=dict(repo=REPO,ref=REF,commit=commit,files=digests,instance=INSTANCE)
                write(LOG/'verified.json',receipt)
                record('backup-verified',commit=commit)
                if backup_only:
                    return
                signed=config()
                record('submitting-stop',commit=commit,instance=INSTANCE)
                stop(signed)
                write(LOG/'stop-accepted.json',dict(instance=INSTANCE,commit=commit,accepted=time.time()))
                record('stop-accepted',commit=commit,instance=INSTANCE)
                return
            except (ConnectionError,URLError,TimeoutError,subprocess.SubprocessError) as exc:
                record('retry',attempt=attempt,error=type(exc).__name__)
                time.sleep(min(60,5*attempt))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check-config',action='store_true')
    cli.add_argument('--backup-only',action='store_true')
    args=cli.parse_args()
    if args.check_config:
        config()
        accessible()
        print('Instance, stop request, pinned Git host and backup read access verified',flush=True)
    else:
        try:
            finish(args.backup_only)
        except Exception as exc:
            record('blocked',error=type(exc).__name__,reason=str(exc)[:300])
            raise
