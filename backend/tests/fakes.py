"""Deterministic sample model outputs (what the browser's model would return) and helpers for tests. No network."""
import io
from PIL import Image


def png(size=(64, 48), fmt='PNG') -> bytes:
    b = io.BytesIO(); Image.new('RGB', size, (120, 30, 30)).save(b, fmt); return b.getvalue()


DIAG = {'appliance_type': 'ceiling_fan', 'problem_summary': 'Fan slow with hum', 'possible_faults': [
    {'fault': 'Worn bearings', 'explanation': 'x', 'confidence': 0.2, 'evidence': [{'source': 'technician_statement', 'detail': 'hums'}]},
    {'fault': 'Weak capacitor', 'explanation': 'y', 'confidence': 0.6, 'evidence': [{'source': 'observed_in_image', 'detail': 'bulging capacitor'}]}],
    'recommended_checks': ['spin by hand'], 'follow_up_questions': ['Does speed change?'], 'safety_requirements': ['Isolate power'], 'requires_escalation': False}
STEPS = {'steps': [{'title': 'Observe', 'instruction': 'Watch the fan', 'kind': 'observation', 'requires_power_off': False},
                   {'title': 'Open canopy', 'instruction': 'Remove canopy', 'kind': 'power_sensitive', 'requires_power_off': False}]}
CHALLENGER = {'agrees': True, 'objections': [], 'missed_checks': [], 'safety_concerns': [], 'revised_confidence': 0.6}


