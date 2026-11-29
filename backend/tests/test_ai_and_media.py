from app.core.exceptions import AIError
from tests.conftest import DIAG, png, register


def test_diagnosis_validated_sorted_and_image_evidence_stripped(client, tech, session_id, fake):
    r = client.post(f'/api/v1/sessions/{session_id}/diagnose', headers=tech['h'])
    assert r.status_code == 201
    d = r.json()
    assert [f['fault'] for f in d['faults']] == ['Weak capacitor', 'Worn bearings']
    assert all(e['source'] != 'observed_in_image' for f in d['faults'] for e in f['evidence'])  # no image was sent
    assert 'not calibrated' in d['confidence_note']
    assert client.get(f'/api/v1/sessions/{session_id}/diagnosis', headers=tech['h']).json()['id'] == d['id']


def test_diagnosis_keeps_image_evidence_when_image_sent(client, tech, session_id, fake):
    m = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('a.png', png(), 'image/png')}, headers=tech['h']).json()
    d = client.post(f'/api/v1/sessions/{session_id}/diagnose', json={'media_ids': [m['id']]}, headers=tech['h']).json()
    assert any(e['source'] == 'observed_in_image' for f in d['faults'] for e in f['evidence'])


def test_invalid_model_json(client, tech, session_id, fake):
    fake.json['diagnosis'] = '{"possible_faults": "not a list"'
    r = client.post(f'/api/v1/sessions/{session_id}/diagnose', headers=tech['h'])
    assert r.status_code == 422  # a reply that is not even a JSON object never reaches the model-output checks
    assert client.get(f'/api/v1/sessions/{session_id}', headers=tech['h']).json()['status'] == 'active'


def test_out_of_range_confidence_rejected(client, tech, session_id, fake):
    bad = dict(DIAG); bad['possible_faults'] = [{'fault': 'x', 'explanation': 'y', 'confidence': 1.7, 'evidence': []}]
    fake.json['diagnosis'] = bad
    assert client.post(f'/api/v1/sessions/{session_id}/diagnose', headers=tech['h']).json()['error']['code'] == 'AI_OUTPUT_INVALID'








def test_steps_need_diagnosis(client, tech, session_id, fake):
    r = client.post(f'/api/v1/sessions/{session_id}/steps/generate', headers=tech['h'])
    assert r.status_code == 409 and r.json()['error']['code'] == 'DIAGNOSIS_REQUIRED'




def test_upload_validation(client, tech, session_id):
    ok = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('x.jpg', png(fmt='JPEG'), 'image/jpeg')}, headers=tech['h'])
    assert ok.status_code == 201 and ok.json()['mime_type'] == 'image/jpeg'
    lie = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('evil.png', b'<script>alert(1)</script>', 'image/png')}, headers=tech['h'])
    assert lie.status_code == 415
    big = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('b.png', b'\x89PNG' + b'0' * (9 * 1024 * 1024), 'image/png')}, headers=tech['h'])
    assert big.status_code == 413
    assert client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('x.png', png(), 'image/png')}).status_code == 401
    other = register(client)
    assert client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('x.png', png(), 'image/png')}, headers=other['h']).status_code == 404
    mid = ok.json()['id']
    assert client.get(f'/api/v1/media/{mid}', headers=tech['h']).headers['content-type'] == 'image/jpeg'
    assert client.get(f'/api/v1/media/{mid}', headers=other['h']).status_code == 404
