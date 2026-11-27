from __future__ import annotations

import hashlib
import json

def instruction_sha(prompts: list[str]) -> str:
    return hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()

def ledger_view(state: dict) -> dict:
    """Build a compact view of the active requirements."""
    entities = []
    for eid, entity in state['entities'].items():
        active = {attr: {'expected': rec['expected_value'], 'since_turn': rec['effective_from_turn']} for attr, rec in entity['attributes'].items() if rec['status'] == 'active'}
        excluded = {attr: {'status': rec['status'], 'since_turn': rec['effective_from_turn']} for attr, rec in entity['attributes'].items() if rec['status'] != 'active'}
        entities.append({'entity_id': eid, 'label': entity['label'], 'kind': entity['kind'], 'region_or_anchor': entity.get('region_or_anchor'), 'origin_turn': entity['origin_turn'], 'required': active, 'excluded': excluded})
    return {'turn': state['turn'], 'entities': entities}
