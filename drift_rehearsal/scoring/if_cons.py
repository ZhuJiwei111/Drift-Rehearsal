from __future__ import annotations

import copy, hashlib, json
from pathlib import Path
from . import rubric as rubric

def judge_config():
    return {'thinking': False, **rubric.SAMPLING, 'max_tokens': rubric.JUDGE_MAX_TOKENS, 'cons_max_tokens': rubric.CONS_MAX_TOKENS, 'id_convention': 'Items outside judge_entities cite extra_<id>; a bare ledger-registered id is rewritten to extra_<id>', 'aligned_crop': {'branches': rubric.CROP_BRANCHES, 'diff_threshold': rubric.CROP_DIFF_THRESHOLD, 'max_bbox_area': rubric.CROP_MAX_BBOX_AREA}, 'seed': 'sha256(prompt_sha256 + image_hashes)[:8] + attempt', 'edge_band_detector': 'RGB max < 24 on >= 0.98 of a full row/column, scanned inward per side', 'edge_band_severity_persistence': 'model judges first appearance; same side within 2% absolute width is shown as reference; deviations are audited, not rejected', 'cv_evidence_policy': 'Cons changed_ratio/dino_sim_prev/dino_sim_source are generated and validated before judging; they are reference only and never force a score. Other CV measurements may be unavailable without blocking.', 'verdicts': f'no uncertain option; cell passes iff score >= {rubric.PASS_THRESHOLD}'}

def build_request(*, method, index, turn, instruction, history, source, previous, current, ledger, cv_record, dimension, cv_evidence_path=None):
    """Prepare an instruction-following or consistency request."""
    source, previous, current = (Path(source), Path(previous), Path(current))
    if dimension not in ('if', 'cons'):
        raise ValueError('Expected instruction-following or consistency dimension')
    if not isinstance(turn, int) or turn < 1 or len(history) != turn:
        raise ValueError('history must end at the requested turn')
    branch = rubric.classify_prompt(instruction)['rubric_branch']
    view = rubric.ledger_view(ledger['turns'][turn])
    required = rubric.judge_entities(view, turn)
    ledger_ids = {e['entity_id'] for e in view['entities']}
    crop_meta, crop_images = ({}, {})
    for dim, reference in (('if', previous), ('cons', source)):
        meta, ref_crop, out_crop = rubric._cv_reference(lambda reference=reference: rubric._aligned_edit_crops(branch, reference, current), lambda reason: ({'applied': False, 'reason': reason}, None, None))
        crop_meta[dim] = meta
        crop_images[dim] = (ref_crop, out_crop)
    images = {'if': [rubric._labeled(previous, 'INPUT BEFORE THIS TURN'), rubric._labeled(current, 'OUTPUT AFTER THIS TURN')], 'cons': [rubric._labeled(source, 'ORIGINAL SOURCE'), rubric._labeled(current, 'CURRENT TURN OUTPUT')]}
    labels = ('ALIGNED CROP - BEFORE', 'ALIGNED CROP - AFTER') if dimension == 'if' else ('ALIGNED CROP - SOURCE', 'ALIGNED CROP - CURRENT')
    if crop_meta[dimension]['applied']:
        ref_crop, out_crop = crop_images[dimension]
        images[dimension] += [rubric._labeled_image(ref_crop, labels[0]), rubric._labeled_image(out_crop, labels[1])]
    evidence = {key: cv_record['evidence'][key] for key in ('changed_ratio', 'dino_sim_prev', 'dino_sim_source')}
    edges = {'source': rubric._cv_reference(lambda: rubric._edge_bands(source), lambda reason: None), 'current': rubric._cv_reference(lambda: rubric._edge_bands(current), lambda reason: None)}
    pixel = rubric._cv_reference(lambda: rubric._pixel_evidence(previous, current, source=source), lambda reason: {'unavailable': reason})
    pixel_for_dim = rubric._pixel_for_dimension(dimension, branch, pixel)
    prompt = rubric.prompt_for(dimension, instruction, history, branch, view, evidence if dimension == 'cons' else None, None, pixel_for_dim, None, crop_meta.get(dimension))
    paths = [previous if dimension == 'if' else source, current]
    image_hashes = [rubric._sha(path) for path in paths]
    seed = rubric._seed_for(hashlib.sha256(prompt.encode()).hexdigest(), image_hashes)
    max_tokens = rubric.CONS_MAX_TOKENS if dimension == 'cons' else rubric.JUDGE_MAX_TOKENS
    record = {'version': rubric.VERSION, 'method': method, 'index': index, 'turn': turn, 'dimension': dimension, 'branch': branch, 'image_hashes': image_hashes, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'judge_config': {**judge_config(), 'max_tokens': max_tokens}, 'seed': seed, 'injected_evidence': rubric._injected_evidence_for(dimension, pixel_for_dim, evidence, edges, [], crop_meta.get(dimension))}
    if dimension == 'if':
        record['pixel_evidence'] = pixel_for_dim
    else:
        record['cv_evidence_path'] = str(Path(cv_evidence_path).resolve()) if cv_evidence_path is not None else None
        record['ledger_sha256'] = hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()
        record['judge_entities'] = required
    return {'record': record, 'prompt': prompt, 'images': images[dimension], 'required_entities': required, 'ledger_entity_ids': ledger_ids, 'max_tokens': max_tokens, 'crop_metadata': crop_meta[dimension]}

def score_request(request, client, first_violation=None):
    """Execute and validate a scoring request."""
    record = copy.deepcopy(request['record'])
    violations = copy.deepcopy(first_violation or {})
    try:
        result, thinking, failed = rubric._judge_with_format_retry(client, request['prompt'], request['images'], record['dimension'], record['seed'], record['turn'], request['required_entities'] if record['dimension'] == 'cons' else None, None, None, request['max_tokens'], request['ledger_entity_ids'] if record['dimension'] == 'cons' else None)
        record['result'] = result
        record['passed'] = result['score'] >= rubric.PASS_THRESHOLD
        if thinking:
            record['thinking'] = thinking[:rubric.TRACE_LIMIT]
            record['thinking_truncated'] = len(thinking) > rubric.TRACE_LIMIT
        if failed:
            record['format_retries'] = failed
        if record['dimension'] == 'cons':
            rewrites = [{'from': e['id_rewritten_from'], 'to': e['entity_id']} for e in result['evidence'] if 'id_rewritten_from' in e]
            if rewrites:
                record['cons_id_rewrites'] = rewrites
            for item in result['evidence']:
                item.pop('first_violated_turn', None)
            rubric.mark_violation_onset(result['evidence'], violations, record['turn'])
        return (record, violations)
    except Exception as exc:
        exc.cell_record = record
        raise
