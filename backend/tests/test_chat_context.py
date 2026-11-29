"""The prompt the server prepares for chat: the current message appears once, follow-ups carry the earlier thread, retrieval keeps
the original problem, and earlier photos stay in view only while they are still relevant."""
from tests.fakes import png


def _parts(fake):
    return [c for c in fake.calls if c[0] == 'chat'][-1][1]


def _text(parts) -> str:
    return ' '.join(p.get('text') or '' for p in parts if p['type'] == 'text')


def _images(parts) -> int:
    return sum(1 for p in parts if p['type'] == 'image')


def test_first_message_is_sent_once_with_context(client, tech, session_id, fake):
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Fan hums and runs slow'}, headers=tech['h'])
    p = _parts(fake)
    assert _text(p).count('Fan hums and runs slow') == 1 and '<technician_input>' in _text(p) and '<knowledge>' in _text(p)
    assert 'Conversation so far' not in _text(p)


def test_follow_up_carries_the_thread_once(client, tech, session_id, fake):
    fake.text = 'Likely a weak capacitor. Spin the blades by hand: do they turn freely?'
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Fan hums and runs slow'}, headers=tech['h'])
    fake.text = 'Then the bearings are fine; test the capacitor next.'
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Yes they turn freely'}, headers=tech['h'])
    t = _text(_parts(fake))
    assert 'Conversation so far' in t and 'Fan hums and runs slow' in t and 'weak capacitor' in t
    assert t.count('Yes they turn freely') == 1  # the current message is not repeated inside the thread


def test_failed_reply_does_not_break_the_next_turn(client, tech, session_id, fake):
    fake.fail['chat'] = True
    r = client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'First try'}, headers=tech['h']).json()
    assert r['ai_status'] == 'unavailable' and r['assistant_message'] is None
    fake.fail.clear()
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Second try'}, headers=tech['h'])
    t = _text(_parts(fake))
    assert 'First try' in t and t.count('Second try') == 1


def test_follow_up_retrieval_keeps_the_original_problem(client, tech, fake, monkeypatch):
    from app.services import ai
    seen = []
    real = ai.kb.retrieve
    async def spy(db, q, **kw):
        seen.append(q); return await real(db, q, **kw)
    monkeypatch.setattr(ai.kb, 'retrieve', spy)
    sid = client.post('/api/v1/sessions', json={'issue_description': 'ceiling fan hums but does not spin', 'appliance_type': 'ceiling_fan'}, headers=tech['h']).json()['id']
    client.post(f'/api/v1/sessions/{sid}/messages', json={'text': 'ceiling fan hums but does not spin'}, headers=tech['h'])
    client.post(f'/api/v1/sessions/{sid}/messages', json={'text': 'what about the capacitor?'}, headers=tech['h'])
    assert 'hums but does not spin' in seen[-1] and 'capacitor' in seen[-1]


def test_earlier_photo_stays_available_for_follow_ups(client, tech, session_id, fake):
    mid = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('x.png', png(), 'image/png')}, headers=tech['h']).json()['id']
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Look at this', 'media_ids': [mid]}, headers=tech['h'])
    assert _images(_parts(fake)) == 1
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Is that black mark a burn?'}, headers=tech['h'])
    last = _parts(fake)
    assert _images(last) == 1 and 'earlier in this session' in _text(last)
    assert '[shared a photo]' in _text(last)


def test_earlier_photo_not_resent_on_every_later_message(client, tech, session_id, fake):
    mid = client.post(f'/api/v1/sessions/{session_id}/images', files={'file': ('x.png', png(), 'image/png')}, headers=tech['h']).json()['id']
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Look at this', 'media_ids': [mid]}, headers=tech['h'])
    for t in ('Regulator is on 5', 'Fan is 6 years old', 'Bearings were greased last year'):
        client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': t}, headers=tech['h'])
    assert _images(_parts(fake)) == 0  # unrelated follow-up: no image tokens
    client.post(f'/api/v1/sessions/{session_id}/messages', json={'text': 'Is the mark in the photo a burn?'}, headers=tech['h'])
    assert _images(_parts(fake)) == 1  # refers to it: photo sent again
