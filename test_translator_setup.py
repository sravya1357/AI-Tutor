"""Access-gate tests: no network, model downloads or dependency installation."""
import json
from types import SimpleNamespace

from scripts import setup_audio_translator as setup


def test_gated_model_never_downloaded_or_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(setup, 'get_token', lambda: 'test-token-not-for-output')
    monkeypatch.setattr(setup, 'HfApi', lambda: SimpleNamespace(model_info=lambda *args, **kwargs: SimpleNamespace(sha=setup.REVISION, gated='auto')))
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def head(self, *args, **kwargs): return SimpleNamespace(status_code=401)
    monkeypatch.setattr(setup.httpx, 'Client', Client)
    calls=[]
    monkeypatch.setattr(setup, 'snapshot_download', lambda *args, **kwargs: calls.append(kwargs))
    result=setup.download(tmp_path/'model')
    assert result['error_code']=='model_access_required' and result['http_status']==401
    assert not result['enabled'] and not calls and not (tmp_path/'model').exists()
    assert 'test-token-not-for-output' not in json.dumps(result)


def test_approved_download_is_pinned_and_remains_disabled(monkeypatch,tmp_path):
    monkeypatch.setattr(setup,'check_access',lambda:dict(repository=setup.REPOSITORY,revision=setup.REVISION,status='accessible',enabled=False))
    monkeypatch.setattr(setup,'get_token',lambda:None)
    def download(repo,**kwargs):
        assert repo==setup.REPOSITORY and kwargs['revision']==setup.REVISION
        assert kwargs['allow_patterns']==setup.FILES
        assert 'pytorch_model.bin' not in kwargs['allow_patterns']
        for name in kwargs['allow_patterns']:
            (kwargs['local_dir']/name).parent.mkdir(parents=True,exist_ok=True)
            (kwargs['local_dir']/name).write_bytes(b'fixture')
    monkeypatch.setattr(setup,'snapshot_download',download)
    result=setup.download(tmp_path)
    assert result['status']=='downloaded' and result['enabled'] is False
    manifest=json.loads((tmp_path/'pilot-manifest.json').read_text())
    assert manifest['revision']==setup.REVISION and len(manifest['sha256'])==len(setup.FILES)
    assert not manifest['enabled'] and not manifest['accuracy_verified']


def test_incomplete_download_does_not_create_success_manifest(monkeypatch,tmp_path):
    monkeypatch.setattr(setup,'check_access',lambda:dict(status='accessible',enabled=False))
    monkeypatch.setattr(setup,'get_token',lambda:None)
    monkeypatch.setattr(setup,'snapshot_download',lambda *args,**kwargs:None)
    result=setup.download(tmp_path)
    assert result['error_code']=='incomplete_download'
    assert not (tmp_path/'pilot-manifest.json').exists()


def test_authenticated_403_reports_model_access_not_missing_login(monkeypatch):
    monkeypatch.setattr(setup,'get_token',lambda:'private-fixture-token')
    monkeypatch.setattr(setup,'HfApi',lambda:SimpleNamespace(model_info=lambda *args,**kwargs:SimpleNamespace(sha=setup.REVISION,gated='auto')))
    class Client:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def head(self,*args,**kwargs):return SimpleNamespace(status_code=403)
    monkeypatch.setattr(setup.httpx,'Client',Client)
    result=setup.check_access()
    assert result['authenticated'] and result['error_code']=='model_approval_required'
    assert result['http_status']==403 and 'hf auth login' not in result['message']
    assert 'private-fixture-token' not in json.dumps(result)
