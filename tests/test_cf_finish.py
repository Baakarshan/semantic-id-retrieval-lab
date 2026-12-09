"""Exercise the shutdown gate using a local bare Git remote and a simulated cloud API."""
import os
from pathlib import Path
import subprocess
import pytest
from cfstudy import finish


def local_remote(tmp_path):
    path=tmp_path/'private.git'
    subprocess.run(['git','init','--bare','-q',str(path)],check=True)
    return str(path)


def test_backup_verified_from_remote_and_resume_on_existing_ref(tmp_path):
    files={'docs/report.md':b'complete','metrics/scores.json':b'{}'}
    repo=local_remote(tmp_path)
    commit=finish.backup(files,repo,finish.REF,os.environ)
    assert finish.backup(files,repo,finish.REF,os.environ)==commit
    with pytest.raises(finish.Blocked,match='differs'):
        finish.backup({**files,'docs/report.md':b'edited'},repo,finish.REF,os.environ)
    assert subprocess.check_output(['git','--git-dir',repo,'rev-parse',finish.REF],text=True).strip()==commit


def test_dashed_ip_hostname_and_hostkey_binding():
    hostkey=b'host-specific public key'
    binding=dict(instance_id=finish.INSTANCE,private_ipv4='10.23.65.247',ssh_host_key_sha256=finish.sha(hostkey))
    finish.validate_binding(binding,'10-23-65-247',['172.17.0.2'],hostkey)
    with pytest.raises(finish.Blocked):
        finish.validate_binding(binding,'10-23-65-247',['172.17.0.2'],b'another key')


def test_fake_stop_only_after_successful_readback(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    repo=local_remote(tmp_path)
    monkeypatch.setattr(finish,'REPO',repo)
    monkeypatch.setattr(finish,'config',lambda: {'test': True})
    monkeypatch.setattr(finish,'accessible',lambda: os.environ)
    calls=[]
    monkeypatch.setattr(finish,'stop',lambda request: calls.append((finish.LOG/'verified.json').exists()))
    monkeypatch.setattr(finish,'validate_complete',lambda: {'report.md':b'report'})
    finish.finish(backup_only=True)
    assert calls==[]
    monkeypatch.setattr(finish,'validate_complete',lambda: {'report.md':b'changed'})
    with pytest.raises(finish.Blocked):
        finish.finish()
    assert calls==[]
    monkeypatch.setattr(finish,'validate_complete',lambda: {'report.md':b'report'})
    finish.finish()
    finish.finish()
    assert calls==[True]
