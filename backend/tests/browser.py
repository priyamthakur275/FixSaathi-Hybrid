"""A TestClient that plays the browser's part of the hybrid flow.

In production the browser asks the server to prepare a grounded prompt, runs it on-device or in the cloud (Firebase AI Logic),
and sends the raw output back to be validated and stored. These tests call the old one-shot URLs; this client turns each call
into the real prepare -> model -> commit exchange, with a scripted model. The server code under test is the real thing."""
import re
from fastapi.testclient import TestClient
from tests.fakes import CHALLENGER


class FakeModel:
    def __init__(self):
        self.json: dict = {}
        self.text = 'Scripted reply'
        self.fail: dict = {}  # op -> exception or anything truthy: the browser could not get an answer
        self.calls: list = []  # (op, parts) of every prompt the server prepared
        self.systems: list = []
        self.source = 'on_device'

    def reported(self, op):
        return {'model_label': 'fake-model', 'inference_source': self.source, 'latency_ms': 5}


ROUTES = re.compile(r'^/api/v1/sessions/([0-9a-f-]{36})/(diagnose|steps/generate|messages|read-nameplate)$')


class _Resp:
    """Wraps a response and lets a test see a prompt-time failure as the old API did."""


class Browser(TestClient):
    model: FakeModel | None = None

    def post(self, url, *a, **kw):
        m = ROUTES.match(url if isinstance(url, str) else str(url))
        if not m or self.model is None:
            return super().post(url, *a, **kw)
        sid, route = m.groups()
        h, js = kw.get('headers'), kw.get('json') or {}
        base = f'/api/v1/sessions/{sid}/ai'
        P = lambda path, body=None: super(Browser, self).post(base + path, json=body or {}, headers=h)
        f = self.model

        def run(op, path, prepare_body=None, commit_extra=None):
            r = P(f'/{path}/prepare', prepare_body)
            if r.status_code >= 300:
                return r, None
            task = r.json()
            f.calls.append((op, task.get('parts', []))); f.systems.append(task.get('system', ''))
            return r, task

        def model_output(op):
            if op in f.fail:
                return None
            out = f.json.get(op, CHALLENGER if op == 'challenger' else None)
            return out

        if route == 'diagnose':
            media = js.get('media_ids') or []
            r, task = run('diagnosis', 'diagnosis', {'media_ids': media})
            if task is None:
                return r
            out = model_output('diagnosis')
            if out is None:
                return super().post(f'{base}/diagnosis/commit', json={}, headers=h)
            c = super().post(f'{base}/diagnosis/commit', json={'output': out, 'media_ids': media, **f.reported('diagnosis')}, headers=h)
            if c.status_code >= 300:
                return c
            r2, t2 = run('challenger', 'challenger')
            if t2 is None:
                return c
            co = model_output('challenger')
            body = {'output': co, **f.reported('challenger')} if co is not None else {'output': None, 'error_code': 'AI_TIMEOUT', **f.reported('challenger')}
            c2 = super().post(f'{base}/challenger/commit', json=body, headers=h)
            c2.status_code_original = c2.status_code
            c2.status_code = 201 if c2.status_code == 200 else c2.status_code
            return c2
        if route == 'steps/generate':
            r, task = run('guidance', 'steps')
            if task is None:
                return r
            out = model_output('guidance')
            c = super().post(f'{base}/steps/commit', json={'output': out, **f.reported('guidance')}, headers=h)
            c.status_code = 201 if c.status_code == 200 else c.status_code
            return c
        if route == 'read-nameplate':
            mid = js.get('media_id')
            r, task = run('nameplate', 'nameplate', {'media_id': mid})
            if task is None:
                return r
            out = model_output('nameplate')
            return super().post(f'{base}/nameplate/commit', json={'output': out, 'media_id': mid, **f.reported('nameplate')}, headers=h)
        # messages
        r = super().post(f'{base}/chat/prepare', json=js, headers=h)
        if r.status_code >= 300:
            return r
        pre = r.json()
        if pre.get('assistant_message'):
            r.status_code = 201
            r._content = __import__('json').dumps({**pre, 'ai_status': 'ok', 'ai_error': None}).encode()
            return r
        task = pre['task']; f.calls.append(('chat', task['parts'])); f.systems.append(task['system'])
        if 'chat' in f.fail:
            r._content = __import__('json').dumps({'user_message': pre['user_message'], 'assistant_message': None, 'ai_status': 'unavailable', 'ai_error': {'code': 'AI_UNAVAILABLE'}}).encode()
            r.status_code = 201
            return r
        c = super().post(f'{base}/chat/commit', json={'user_message_id': pre['user_message']['id'], 'text': f.text, **f.reported('chat')}, headers=h)
        if c.status_code >= 300:
            return c
        c._content = __import__('json').dumps({'user_message': pre['user_message'], 'assistant_message': c.json(), 'ai_status': 'ok', 'ai_error': None}).encode()
        c.status_code = 201
        return c
