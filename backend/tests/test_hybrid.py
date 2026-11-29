"""The hybrid contract: the server prepares a grounded prompt, the browser runs the model, and the server treats the reply as untrusted."""
from tests.fakes import DIAG, STEPS
from tests.conftest import register


def _post(client, tech, sid, path, body=None):
    return client.post(f'/api/v1/sessions/{sid}/ai/{path}', json=body or {}, headers=tech['h'])


def test_server_runs_no_model_and_says_so(client):
    h = client.get('/health').json()
    assert h['ai']['server_side_inference'] is False and 'firebase' in h['ai']['provider']


def test_prepare_returns_prompt_with_records_and_wrapped_input(client, tech, session_id):
    r = _post(client, tech, session_id, 'diagnosis/prepare')
    assert r.status_code == 200
    t = r.json()
    assert t['json'] is True and 'Return ONLY one JSON object' in t['system']
    text = ' '.join(p.get('text', '') for p in t['parts'] if p['type'] == 'text')
    assert '<knowledge>' in text and '<technician_input>' in text


def test_chat_reply_is_checked_before_it_is_stored(client, tech, session_id):
    pre = _post(client, tech, session_id, 'chat/prepare', {'text': 'Fan hums and runs slow'}).json()
    assert pre['task']['allowed_ids'] and pre['assistant_message'] is None
    c = _post(client, tech, session_id, 'chat/commit', {'user_message_id': pre['user_message']['id'],
              'text': 'Probably the capacitor [made:up_id] and [%s].' % pre['task']['allowed_ids'][0], 'model_label': 'gemini-nano', 'inference_source': 'on_device', 'latency_ms': 900})
    assert c.status_code == 200
    m = c.json()
    assert 'made:up_id' not in m['message'] and pre['task']['allowed_ids'][0] in m['message']
    assert m['meta']['inference_source'] == 'on_device' and m['meta']['removed_invalid_citations'] == 1


def test_chat_commit_rejects_a_message_from_another_session(client, tech, session_id):
    pre = _post(client, tech, session_id, 'chat/prepare', {'text': 'Fan hums'}).json()
    other = client.post('/api/v1/sessions', json={'issue_description': 'x', 'appliance_type': 'ceiling_fan'}, headers=tech['h']).json()['id']
    assert _post(client, tech, other, 'chat/commit', {'user_message_id': pre['user_message']['id'], 'text': 'hi'}).status_code == 404


def test_stranger_cannot_prepare_or_commit(client, tech, session_id):
    other = register(client, org='Other Co')
    assert _post(client, other, session_id, 'diagnosis/prepare').status_code == 404
    assert _post(client, other, session_id, 'diagnosis/commit', {'output': DIAG}).status_code == 404


def test_diagnosis_commit_drops_citations_the_server_did_not_retrieve(client, tech, session_id):
    bad = {**DIAG, 'possible_faults': [{**DIAG['possible_faults'][1], 'status': 'supported_by_records', 'record_ids': ['invented:1']}]}
    d = _post(client, tech, session_id, 'diagnosis/commit', {'output': bad, 'inference_source': 'cloud', 'model_label': 'gemini-2.5-flash'}).json()
    f = d['faults'][0]
    assert f['record_ids'] == [] and f['status'] == 'unverified_hypothesis'
    assert d['model_identifier'].startswith('cloud:')


def test_overlong_fields_from_a_small_model_are_trimmed_not_rejected(client, tech, session_id):
    long = {**DIAG, 'problem_summary': 'x' * 5000}
    r = _post(client, tech, session_id, 'diagnosis/commit', {'output': long})
    assert r.status_code == 200 and len(r.json()['problem_summary']) < 5000


def test_unusable_output_is_a_clear_422_so_the_browser_can_retry_in_the_cloud(client, tech, session_id):
    r = _post(client, tech, session_id, 'diagnosis/commit', {'output': {'possible_faults': 'nope'}})
    assert r.status_code == 422 and r.json()['error']['code'] == 'AI_OUTPUT_INVALID'


def test_steps_commit_still_locks_power_work_whatever_the_model_says(client, tech, session_id):
    _post(client, tech, session_id, 'diagnosis/commit', {'output': DIAG})
    steps = _post(client, tech, session_id, 'steps/commit', {'output': STEPS}).json()
    locked = [s for s in steps if s['requires_power_off']]
    assert locked and all(s['locked'] and s['instruction'] is None for s in locked)


def test_challenger_failure_fails_open(client, tech, session_id):
    _post(client, tech, session_id, 'diagnosis/commit', {'output': DIAG})
    d = _post(client, tech, session_id, 'challenger/commit', {'output': None, 'error_code': 'AI_TIMEOUT'}).json()
    assert d['challenger']['status'] == 'unavailable'
    assert _post(client, tech, session_id, 'steps/commit', {'output': STEPS}).status_code == 200


def test_pdf_request_is_answered_by_the_server_without_a_model(client, tech, session_id):
    r = _post(client, tech, session_id, 'chat/prepare', {'text': 'Generate a repair report PDF'}).json()
    assert r['task'] is None and r['assistant_message']['meta']['action'] == 'pdf_report'
