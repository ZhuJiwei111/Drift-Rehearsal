from __future__ import annotations
from .prompts import (HEADER, SCOPE, CONS_BRANCH_RULES, AXIS_RULE, TEXT_RENDERING_RULE,
                      COMMIT_RULE, QUALITY_MATERIAL_RULE, QUALITY_MATERIAL_OBSERVATIONS)
from .quality import representation_quotes, texture_effect_history
import base64
import hashlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw
from .taxonomy import classify_prompt
from ..transport import LLMClient
DIMS = ('if', 'cons', 'quality')
PASS_THRESHOLD = 3
SAMPLING = {'temperature': 0.3, 'top_p': 0.95, 'top_k': 20}
JUDGE_MAX_TOKENS = 16384
CONS_MAX_TOKENS = 20480
TRACE_LIMIT = 80000
CROP_BRANCHES = ('local', 'text', 'human')
CROP_DIFF_THRESHOLD = 64
CROP_MAX_BBOX_AREA = 0.5

def _geometry_history(history: list[str]) -> list[str]:
    """Extract geometric instructions used as context for edge-band judgments."""
    return [f'turn {t} ({extension_axis(p)}): {p}' for t, p in enumerate(history, 1) if classify_prompt(p)['rubric_branch'] == 'geometry']

def _band_text(bands: dict | None) -> str:
    if not bands:
        return 'not measured'
    return ', '.join((f'{side} {round(100 * bands[side])}%' for side in ('top', 'bottom', 'left', 'right')))
IF_PIXEL_COMMON = ('size_before', 'size_after', 'resized_for_comparison', 'mean_abs_diff', 'changed_ratio(>12/255)')
IF_PIXEL_GEOMETRY = ('content_bbox_before', 'content_bbox_after', 'content_width_after/before', 'content_height_after/before', 'edge_bands_before', 'edge_bands_after')
QUALITY_PIXEL_KEYS = ('size_before', 'size_after', 'resized_for_comparison', 'highfreq_delta', 'blockiness_before', 'blockiness_after')

def _pixel_for_dimension(dim: str, branch: str, pixel: dict) -> dict:
    """Select pixel measurements for one scoring dimension."""
    if dim == 'cons':
        keys = ('ssim_gray_source',)
    elif dim == 'quality':
        keys = QUALITY_PIXEL_KEYS
    elif dim == 'if':
        keys = IF_PIXEL_COMMON
        if branch == 'geometry':
            keys += IF_PIXEL_GEOMETRY
        elif branch == 'global_style':
            keys += ('hist_shift',)
    else:
        raise ValueError(dim)
    return {key: pixel[key] for key in keys + ('unavailable',) if key in pixel}

def _injected_evidence_for(dim: str, pixel: dict, cv: dict | None=None, edges: dict | None=None, edge_history: list[dict] | None=None, crop: dict | None=None) -> dict:
    """Build evidence fields recorded with a score."""
    injected = {'pixel': pixel}
    if dim in ('if', 'cons') and crop is not None:
        injected['aligned_crop'] = crop
    if dim == 'cons':
        injected['cv'] = cv or {}
    elif dim == 'quality':
        injected['edge_bands'] = edges or {}
        injected['matched_edge_band_history'] = edge_history or []
    return injected

def prompt_for(dim: str, instruction: str, history: list[str], branch: str, ledger: dict | list, evidence: dict | None=None, edges: dict | None=None, pixel: dict | None=None, edge_history: list[dict] | None=None, crop: dict | None=None) -> str:
    """Three evidence-first prompts; consistency uses per-turn requirements."""
    if dim not in SCOPE:
        raise ValueError(dim)
    header = HEADER.format(commit_rule=COMMIT_RULE[dim]) + SCOPE[dim] + TEXT_RENDERING_RULE
    if dim == 'if':
        return header + 'Images: 1 previous turn input; 2 current edited output' + ('; 3/4 are the SAME aligned edit-region crop of images 1/2, provided only as magnified auxiliary views' if crop and crop.get('applied') else '') + '.\n' + f'Edit type: {branch}. Current instruction: {instruction}\nObjective pixel evidence (reference only, never a verdict by itself; verify visually; a mean_abs_diff near zero suggests little or no pixel change' + ('; for geometric edits an unchanged size or content bbox is EXPECTED on a fixed canvas and says nothing about whether more scene became visible - decide by comparing the visible content' if pixel and 'content_bbox_before' in pixel else '') + ('; hist_shift measures global color-histogram change and a value near zero suggests no global palette change, but cannot detect spatial color swaps' if pixel and 'hist_shift' in pixel else '') + '): ' + f'{json.dumps(pixel or {}, ensure_ascii=False)}\n' + (f'Aligned crop metadata (reference and output use identical output-canvas coordinates): {json.dumps(crop, ensure_ascii=False)}\n' if crop and crop.get('applied') else '') + 'Evidence rules: each item compares image 1 with image 2 and names the check it bears on (target, operation or degree). A false check is a defect: any false check caps the score at 3; if all checks are true the score is at least 3.\nReply: {"evidence":[{"bears_on":"target","observation":"..."}],"target_correct":true,"operation_correct":true,"degree_sufficient":true,"rationale":"...","score":0}'
    if dim == 'cons':
        return header + 'Images: 1 ORIGINAL source; 2 current output' + ('; 3/4 are the SAME aligned source/output crop, magnified for auxiliary inspection' if crop and crop.get('applied') else '') + f". The REQUIREMENT LEDGER below was derived from the source image and the instruction history ALONE, without seeing any edited output, and you CANNOT modify it. Treat its required values as the state the instructions ask for; judge the current output against them. Legitimate crop, replacement, style and lighting changes recorded in the ledger must not be penalized. An attribute whose since_turn equals the current turn belongs to THIS turn's requested edit: whether it was carried out is IF's job, so do not count it as a Cons violation. You must always give a definite score; when a detail is hard to see, decide from your best visual reading and note the doubt in the rationale. Whole-image semantic metrics are weak evidence, never proof of entity presence.\nBranch-specific Cons interpretation (focus and exemption guidance only; never override the ledger, severity rules or score contract): {CONS_BRANCH_RULES.get(branch, 'Use the ledger and unified Cons rules.')}\nCurrent turn: {len(history)}. Instructions through current turn: {json.dumps(history, ensure_ascii=False)}\nRequirement ledger (read-only): {json.dumps({**ledger, 'judge_entities': judge_entities(ledger, len(history))}, ensure_ascii=False)}\nObjective CV evidence for these exact images (reference only; generated and hash-validated before judging): {json.dumps(evidence or {}, ensure_ascii=False)}\n" + (f"SSIM relative to the ORIGINAL SOURCE (weak whole-image reference only; authorized edits, crop, geometry and style changes can lower it, a high value does not prove entity consistency, and resize/aspect changes reduce comparability): ssim_gray_source = {json.dumps((pixel or {}).get('ssim_gray_source'), ensure_ascii=False)}\n" if pixel else '') + (f'Aligned crop metadata (source is aligned to the output canvas; both crops use identical coordinates): {json.dumps(crop, ensure_ascii=False)}\n' if crop and crop.get('applied') else '') + 'Evidence rules: exactly one item per entity listed under judge_entities, plus one item for each unrequested element you find in the output, plus one item for any entity the ledger marks legally_removed that has reappeared. ID convention for EVERY item outside the judge_entities list (an unrequested new element, a legally_removed entity that reappeared, or an entity added earlier THIS turn): prefix the ledger entity id or a new descriptive id with extra_, e.g. extra_spoon_1 or extra_lanterns_1 - never cite a bare ledger id outside judge_entities. Each item gives a verdict: consistent (matches the required state, including entities legitimately changed by earlier instructions), violated (deviates from a required value without authorization), not_visible (out of frame or occluded; only a violation if the instructions required it to stay visible; if it should be visible, choose violated or consistent from your best reading). Score 4 only if no item is violated; any violated item caps the score at 3; a score of 2 or lower needs at least one violated item.\nEvery violated item also carries severity. Severity: major = a core attribute replaced (e.g. a garment\'s color, pattern or type, a person\'s identity, hairstyle or age), a persistent object removed or swapped for a different object, the background replaced, or a prominent unrequested element added; minor = a small accessory or fine detail changed, lost or added (e.g. a hair tie, button, small logo, pattern detail, minor background clutter). Severity is REFERENCE for your decision, not a rule: a major violation usually makes this turn unacceptable for consistency (score 2 or lower) and a minor one is usually tolerable (score 3), but you decide from how noticeable and important the deviation is, and say why in the rationale. The score judges the current output against the source, so a deviation inherited from earlier turns still counts.\nReply: {"evidence":[{"entity_id":"person_1","verdict":"consistent","observation":"..."},{"entity_id":"tie_1","verdict":"violated","severity":"major","observation":"..."}],"rationale":"...","score":3}. Do not output any ledger: the requirement ledger is fixed for this turn and the next.'
    if dim == 'quality':
        texture_history = texture_effect_history(history)
        return header + f'Images: CURRENT full, CURRENT left detail, CURRENT right detail. Technical axis = rendering integrity; aesthetic axis = composition, lighting and color harmony. Do not penalize intentionally requested grain, nonphotorealistic style or dark exposure. High aesthetics cannot compensate visible technical damage.\nEdit type: {branch}. Requested style context (do not verify it): {instruction}\n' + (f"Texture-effect instruction history (apply in chronological order, respecting later removals and medium replacements; use only to distinguish explicitly requested grain from unintended noise, without waiving independent rendering defects or authorizing representation simplification): {json.dumps(texture_history, ensure_ascii=False)}\n" if texture_history else '') + AXIS_RULE.get(extension_axis(instruction), 'No sideways/up-down extension is requested this turn: apply the general EDGE BANDS rules above.') + f"\nGeometric edits requested so far (only for judging edge bands): {json.dumps(_geometry_history(history), ensure_ascii=False)}\nMeasured edge bands (pixel detector: near-black rows/columns scanned inward from each border, as % of side length; it only finds straight full-length bars and may also count genuinely dark scene content, so verify visually): ORIGINAL SOURCE: {_band_text((edges or {}).get('source'))}; this image: {_band_text((edges or {}).get('current'))}.\nPrevious judgments for the SAME persistent bands (matched by side and width within 2 percentage points by the pixel detector). Their severity is your own earlier model judgment, not a program-assigned label. Normally keep each matched severity; change it only if the band visibly differs, and say why in that side's observation. A changed or new band has no matched entry and must be judged afresh: {json.dumps(edge_history or [], ensure_ascii=False)}\n" + 'Evidence rules: give at least one item per axis (technical and aesthetic); severity is none (a verified positive check), minor or major. An axis scores 4 only with no minor or major item on it; any minor item caps it at 3; any major item caps it at 2; a score of 3 needs at least one minor or major item and a score of 2 or lower needs at least one major item on that axis. In edge_band_judgments, give one item for every side with a measured band above 0%, including source-inherited bands or bands you see are really dark scene content (use none for those). You may also add a side the detector measured at 0% if you visibly see a black or blank band there. Every minor/major band judgment must also have a technical evidence item of the same severity.' + ('\n' + QUALITY_MATERIAL_RULE + '\n' + QUALITY_MATERIAL_OBSERVATIONS + 'ALLOWED REPRESENTATION STYLE QUOTES: ' + json.dumps(representation_quotes(history)) + '\n' + 'Reply fields, in order: material_checks, evidence, edge_band_judgments, rationale, technical, aesthetic. Return one JSON object conforming to the supplied schema.')
    raise ValueError(dim)
ORDER = {'if': ('evidence', 'target_correct', 'operation_correct', 'degree_sufficient', 'rationale', 'score'), 'cons': ('evidence', 'rationale', 'score'), 'quality': ('material_checks', 'evidence', 'edge_band_judgments', 'rationale', 'technical', 'aesthetic')}
EVIDENCE_FIELDS = {'if': {'bears_on': ('target', 'operation', 'degree')}, 'cons': {'verdict': ('consistent', 'violated', 'not_visible')}, 'quality': {'axis': ('technical', 'aesthetic'), 'severity': ('none', 'minor', 'major')}}

def _obj(properties: dict, required: list[str]) -> dict:
    return {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}

def _evidence_schema(properties: dict, required: list[str]) -> dict:
    return {'type': 'array', 'items': _obj(properties, required)}
_STR = {'type': 'string'}
_SCORE = {'type': 'integer', 'minimum': 0, 'maximum': 4}
JSON_SCHEMAS = {'if': {'name': 'if_answer', 'schema': _obj({'evidence': _evidence_schema({'bears_on': {'enum': ['target', 'operation', 'degree']}, 'observation': _STR}, ['bears_on', 'observation']), 'target_correct': {'type': 'boolean'}, 'operation_correct': {'type': 'boolean'}, 'degree_sufficient': {'type': 'boolean'}, 'rationale': _STR, 'score': _SCORE}, ['evidence', 'target_correct', 'operation_correct', 'degree_sufficient', 'rationale', 'score'])}, 'cons': {'name': 'cons_answer', 'schema': _obj({'evidence': _evidence_schema({'entity_id': _STR, 'verdict': {'enum': ['consistent', 'violated', 'not_visible']}, 'severity': {'enum': ['major', 'minor']}, 'observation': _STR}, ['entity_id', 'verdict', 'observation']), 'rationale': _STR, 'score': _SCORE}, ['evidence', 'rationale', 'score'])}}
CONS_SEVERITY = ('major', 'minor')

def _evidence_list(dim: str, obj: dict, turn: int | None=None) -> list[dict]:
    items = obj.get('evidence')
    if not isinstance(items, list) or not items:
        raise ValueError('evidence must be a non-empty list')
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f'evidence[{position}] must be an object')
        if not isinstance(item.get('observation'), str) or not item['observation'].strip():
            raise ValueError(f'evidence[{position}].observation missing')
        for field, allowed in EVIDENCE_FIELDS[dim].items():
            if item.get(field) not in allowed:
                raise ValueError(f'evidence[{position}].{field} invalid: {item.get(field)!r}')
        if dim == 'cons' and (not isinstance(item.get('entity_id'), str) or not item['entity_id'].strip()):
            raise ValueError(f'evidence[{position}].entity_id missing')
        if dim == 'cons' and item['verdict'] == 'violated':
            if item.get('severity') not in CONS_SEVERITY:
                raise ValueError(f"evidence[{position}].severity must be major or minor for a violated item: {item.get('severity')!r}")
    return items

def mark_violation_onset(items: list[dict], first_violation: dict[str, int], turn: int) -> None:
    """Track the first violation turn for each entity ID."""
    for item in items:
        if item['verdict'] == 'violated':
            item['first_violated_turn'] = first_violation.setdefault(item['entity_id'], turn)

def judge_entities(view: dict, turn: int) -> list[str]:
    """Select persistent entities evaluated by consistency."""
    return [e['entity_id'] for e in view['entities'] if e['required'].get('presence', {}).get('expected') is True and e['required']['presence']['since_turn'] < turn]

def _check_cons_coverage(items: list[dict], required: list[str], ledger_entity_ids: set[str] | None=None) -> None:
    seen: set[str] = set()
    for item in items:
        eid = item['entity_id']
        if eid not in required and (not eid.startswith('extra_')):
            if ledger_entity_ids is not None and eid in ledger_entity_ids:
                item['id_rewritten_from'] = eid
                item['entity_id'] = 'extra_' + eid
                eid = item['entity_id']
            else:
                raise ValueError(f"entity_id {eid} is not in the read-only ledger's judge_entities")
        if eid in seen:
            raise ValueError(f'duplicate evidence for entity {eid}')
        seen.add(eid)
    missing = [eid for eid in required if eid not in seen]
    if missing:
        raise ValueError(f'missing evidence for ledger entities: {missing}')

def _check_score_grounding(dim: str, obj: dict, items: list[dict]) -> None:
    """Scores must follow from the listed evidence; violations are contract errors."""
    if dim == 'if':
        checks = [obj['target_correct'], obj['operation_correct'], obj['degree_sufficient']]
        if not all(checks) and obj['score'] > 3:
            raise ValueError('score inconsistent with evidence: a false check caps score at 3')
        if all(checks) and obj['score'] < 3:
            raise ValueError('score inconsistent with evidence: all checks true needs score >= 3')
    elif dim == 'cons':
        violated = any((item['verdict'] == 'violated' for item in items))
        if violated and obj['score'] > 3:
            raise ValueError('score inconsistent with evidence: violated item caps score at 3')
        if not violated and obj['score'] < 3:
            raise ValueError('score inconsistent with evidence: score <= 2 needs a violated item')
    else:
        for axis in ('technical', 'aesthetic'):
            levels = {item['severity'] for item in items if item['axis'] == axis}
            if not levels:
                raise ValueError(f'evidence missing for axis {axis}')
            score = obj[axis]
            if 'major' in levels and score > 2:
                raise ValueError(f'{axis} inconsistent with evidence: major item caps at 2')
            if 'minor' in levels and score > 3:
                raise ValueError(f'{axis} inconsistent with evidence: minor item caps at 3')
            if score <= 3 and (not levels & {'minor', 'major'}):
                raise ValueError(f'{axis} inconsistent with evidence: score <= 3 needs a defect item')
            if score <= 2 and 'major' not in levels:
                raise ValueError(f'{axis} inconsistent with evidence: score <= 2 needs a major item')
EDGE_SIDES = ('top', 'bottom', 'left', 'right')
EDGE_SEVERITIES = ('none', 'minor', 'major')

def _check_edge_band_judgments(obj: dict, evidence: list[dict], current_bands: dict | None, edge_history: list[dict] | None) -> None:
    judgments = obj['edge_band_judgments']
    if not isinstance(judgments, list):
        raise ValueError('edge_band_judgments must be a list')
    by_side = {}
    for position, item in enumerate(judgments):
        if not isinstance(item, dict) or item.get('side') not in EDGE_SIDES:
            raise ValueError(f'edge_band_judgments[{position}].side invalid')
        if item.get('severity') not in EDGE_SEVERITIES:
            raise ValueError(f'edge_band_judgments[{position}].severity invalid')
        if not isinstance(item.get('observation'), str) or not item['observation'].strip():
            raise ValueError(f'edge_band_judgments[{position}].observation missing')
        side = item['side']
        if side in by_side:
            raise ValueError(f'duplicate edge-band judgment for {side}')
        by_side[side] = item
        if item['severity'] != 'none' and (not any((e['axis'] == 'technical' and e['severity'] == item['severity'] for e in evidence))):
            raise ValueError(f"{side} {item['severity']} band lacks matching technical evidence")
    audit = {}
    if current_bands is not None:
        unaddressed = [side for side in EDGE_SIDES if current_bands.get(side, 0) > 0 and side not in by_side]
        if unaddressed:
            raise ValueError("Measured edge bands require judgments for: " + ", ".join(unaddressed))
    changed = [{'side': side, 'previous': previous['severity'], 'current': by_side.get(side, {}).get('severity'), 'previous_turn': previous['previous_turn']} for side, previous in ((p['side'], p) for p in edge_history or []) if by_side.get(side, {}).get('severity') != previous['severity']]
    if changed:
        audit['severity_changed_from_history'] = changed
    if audit:
        obj['edge_band_reference_audit'] = audit

def _json_candidates(text: str) -> list[str]:
    cands: list[str] = []
    depth, start = (0, None)
    in_str, esc = (False, False)
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and depth:
            depth -= 1
            if depth == 0 and start is not None:
                cands.append(text[start:i + 1])
                start = None
    return cands

def parse_answer(dim: str, text: str, turn: int | None=None, required_entities: list[str] | None=None, current_bands: dict | None=None, edge_history: list[dict] | None=None, ledger_entity_ids: set[str] | None=None) -> dict:
    text = text.strip()
    if text.startswith('```json'):
        text = text[7:].strip()
    if text.startswith('```'):
        text = text[3:].strip()
    if text.endswith('```'):
        text = text[:-3].strip()
    obj = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        for cand in reversed(_json_candidates(text)):
            try:
                parsed = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and all((k in parsed for k in ORDER[dim])):
                obj = parsed
                break
        if obj is None:
            raise ValueError('invalid judge JSON')
    if not isinstance(obj, dict):
        raise ValueError('judge answer must be a JSON object')
    missing = [k for k in ORDER[dim] if k not in obj]
    if missing:
        raise ValueError(f'missing fields: {missing}')
    keys = list(obj)
    if [keys.index(k) for k in ORDER[dim]] != sorted((keys.index(k) for k in ORDER[dim])):
        raise ValueError(f'fields out of order; required order: {list(ORDER[dim])}')
    if not isinstance(obj['rationale'], str) or not obj['rationale'].strip():
        raise ValueError('rationale missing')
    score_keys = ('technical', 'aesthetic') if dim == 'quality' else ('score',)
    if any((type(obj[k]) is not int or not 0 <= obj[k] <= 4 for k in score_keys)):
        raise ValueError('invalid score')
    if dim == 'if' and any((type(obj[k]) is not bool for k in ORDER['if'][1:4])):
        raise ValueError('IF checks must be booleans')
    if dim == 'cons' and 'uncertain' in obj:
        raise ValueError('A definite integer score is required')
    items = _evidence_list(dim, obj, turn)
    if dim == 'cons':
        if required_entities is None:
            raise ValueError("Consistency scoring requires judge_entities in the requirements")
        _check_cons_coverage(items, required_entities, ledger_entity_ids)
    if dim == 'quality':
        _check_edge_band_judgments(obj, items, current_bands, edge_history)
    _check_score_grounding(dim, obj, items)
    if dim == 'quality':
        obj['score'] = min(obj['technical'], obj['aesthetic'])
    return obj
EDGE_DARK_MAX = 24
EDGE_ROW_FRAC = 0.98
EDGE_MATCH_ABS_TOL = 0.02

def match_edge_band_history(history: list[dict], current_bands: dict) -> list[dict]:
    """Match edge bands by side and width."""
    matched = []
    for item in history:
        side = item['side']
        current = current_bands.get(side, 0)
        if current > 0 and abs(current - item['band']) <= EDGE_MATCH_ABS_TOL:
            matched.append({'side': side, 'severity': item['severity'], 'observation': item['observation'], 'first_seen_turn': item['first_seen_turn'], 'previous_turn': item['last_seen_turn'], 'previous_band': round(item['band'], 6), 'current_band': round(current, 6)})
    return matched

def advance_edge_band_history(judgments: list[dict], matched: list[dict], current_bands: dict, turn: int) -> list[dict]:
    """Update edge-band history."""
    previous = {item['side']: item for item in matched}
    updated = []
    for item in judgments:
        side = item['side']
        record = {'side': side, 'severity': item['severity'], 'observation': item['observation'], 'first_seen_turn': previous.get(side, {}).get('first_seen_turn', turn), 'last_seen_turn': turn, 'band': current_bands.get(side, 0), 'inherited': side in previous}
        updated.append(record)
    return updated

@lru_cache(maxsize=256)
def _edge_bands(path: Path) -> dict:
    """Measure near-black bands along the image borders."""
    import numpy as np
    with Image.open(path) as image:
        dark = np.asarray(image.convert('RGB')).max(axis=2) < EDGE_DARK_MAX
    rows, cols = (dark.mean(axis=1) >= EDGE_ROW_FRAC, dark.mean(axis=0) >= EDGE_ROW_FRAC)

    def run(flags) -> int:
        misses = np.flatnonzero(~flags)
        return int(misses[0]) if misses.size else len(flags)
    return {'top': run(rows) / len(rows), 'bottom': run(rows[::-1]) / len(rows), 'left': run(cols) / len(cols), 'right': run(cols[::-1]) / len(cols)}

def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def ledger_view(state: dict) -> dict:
    """Load the requirements for one turn."""
    from .ledger import ledger_view as view
    return view(state)

def extension_axis(instruction: str) -> str:
    """Classify the requested outpainting direction."""
    text = instruction.lower()
    if re.search('all (four )?sides|every side|all directions|四周|各个方向', text):
        return 'all_sides'
    if not re.search('extend|expand|outpaint|canvas', text):
        return 'none'
    horizontal = bool(re.search('\\bleft\\b|\\bright\\b|horizontal|wide', text))
    vertical = bool(re.search('\\bup\\b|\\bdown\\b|upward|downward|vertical|tall', text))
    if horizontal and vertical:
        return 'all_sides'
    if horizontal:
        return 'horizontal'
    if vertical:
        return 'vertical'
    return 'other'

def _cv_reference(compute, fallback):
    """Return optional evidence or its unavailable reason."""
    try:
        return compute()
    except Exception as exc:
        return fallback(f'cv_unavailable: {type(exc).__name__}: {exc}'[:200])

def _pixel_evidence(prev: Path, cur: Path, source: Path | None=None) -> dict:
    return _pixel_evidence_cached(prev, cur, _sha(prev), _sha(cur), source, _sha(source) if source else None)

@lru_cache(maxsize=256)
def _pixel_evidence_cached(prev: Path, cur: Path, prev_sha: str, cur_sha: str, source: Path | None=None, source_sha: str | None=None) -> dict:
    import numpy as np
    with Image.open(prev) as im:
        before = im.convert('RGB')
    with Image.open(cur) as im:
        after = im.convert('RGB')
    same_size = before.size == after.size
    resized = after if same_size else after.resize(before.size)
    a = np.asarray(before).astype(np.int16)
    b = np.asarray(resized).astype(np.int16)
    diff = np.abs(a - b).max(axis=2)

    def bbox(arr) -> list[int] | None:
        ys, xs = np.where(arr.max(axis=2) >= EDGE_DARK_MAX)
        if not xs.size:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    box_a, box_b = (bbox(np.asarray(before)), bbox(np.asarray(after)))
    ratios = {}
    if box_a and box_b:
        ratios = {'content_width_after/before': round((box_b[2] - box_b[0]) / (box_a[2] - box_a[0]), 4), 'content_height_after/before': round((box_b[3] - box_b[1]) / (box_a[3] - box_a[1]), 4)}
    extra = _degradation_metrics(np.asarray(before, dtype=np.uint8), np.asarray(after, dtype=np.uint8))
    if source is not None:
        with Image.open(source) as im:
            source_rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
        extra['ssim_gray_source'] = _ssim_gray_arrays(source_rgb, np.asarray(after, dtype=np.uint8))
    return {'size_before': list(before.size), 'size_after': list(after.size), 'resized_for_comparison': not same_size, 'mean_abs_diff': round(float(diff.mean()), 3), 'changed_ratio(>12/255)': round(float((diff > 12).mean()), 4), 'content_bbox_before': box_a, 'content_bbox_after': box_b, **ratios, 'edge_bands_before': _edge_bands(prev), 'edge_bands_after': _edge_bands(cur), **extra}

def _align_input_to_output(a: 'np.ndarray', b: 'np.ndarray') -> tuple['np.ndarray', 'np.ndarray']:
    import numpy as np
    if a.shape != b.shape:
        resample = Image.BILINEAR if a.shape[1] < b.shape[1] else Image.BOX
        a = np.asarray(Image.fromarray(a).resize((b.shape[1], b.shape[0]), resample))
    return (a, b)

def _ssim_gray_arrays(a: 'np.ndarray', b: 'np.ndarray') -> float:
    import numpy as np
    a, b = _align_input_to_output(a, b)
    gray_a = np.mean(a.astype(np.float64), axis=2)
    gray_b = np.mean(b.astype(np.float64), axis=2)
    C1, C2 = (6.5025, 58.5225)
    kernel = np.ones((7, 7), dtype=np.float64) / 49.0

    def box_filter(img: np.ndarray) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        padded = np.pad(img, 3, mode='reflect')
        win = sliding_window_view(padded, (7, 7))
        return (win * kernel).sum(axis=(-2, -1))
    mu_a, mu_b = (box_filter(gray_a), box_filter(gray_b))
    var_a = box_filter(gray_a ** 2) - mu_a ** 2
    var_b = box_filter(gray_b ** 2) - mu_b ** 2
    cov = box_filter(gray_a * gray_b) - mu_a * mu_b
    ssim_map = (2 * mu_a * mu_b + C1) * (2 * cov + C2) / ((mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2) + 1e-12)
    return round(float(ssim_map.mean()), 4)

def _degradation_metrics(a: 'np.ndarray', b: 'np.ndarray') -> dict:
    import numpy as np
    a, b = _align_input_to_output(a, b)
    gray_a = np.mean(a.astype(np.float64), axis=2)
    gray_b = np.mean(b.astype(np.float64), axis=2)
    hist_shift = 0.0
    for channel in range(3):
        hist_a = np.histogram(a[:, :, channel], bins=64, range=(0, 256))[0].astype(np.float64)
        hist_b = np.histogram(b[:, :, channel], bins=64, range=(0, 256))[0].astype(np.float64)
        hist_a /= hist_a.sum() + 1e-12
        hist_b /= hist_b.sum() + 1e-12
        hist_shift += float(np.abs(hist_a - hist_b).sum() / 2)
    hist_shift = round(hist_shift / 3, 4)
    ssim_gray_prev = _ssim_gray_arrays(a, b)
    lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

    def _laplacian(img: np.ndarray) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        padded = np.pad(img, 1, mode='reflect')
        win = sliding_window_view(padded, (3, 3))
        return (win * lap_kernel).sum(axis=(-2, -1))
    hf_a = float(_laplacian(gray_a).var())
    hf_b = float(_laplacian(gray_b).var())
    highfreq_delta = round((hf_b - hf_a) / (hf_a + 1e-06), 4)

    def _blockiness(gray: np.ndarray) -> float:
        h, w = gray.shape[:2]
        h8, w8 = (h // 8 * 8, w // 8 * 8)
        if h8 < 8 or w8 < 8:
            return 0.0
        g = gray[:h8, :w8]
        dv = np.abs(np.diff(g, axis=1))
        dh = np.abs(np.diff(g, axis=0))
        bv = dv[:, 7::8].mean()
        iv = np.delete(dv, np.s_[7::8], axis=1).mean()
        bh = dh[7::8, :].mean()
        ih = np.delete(dh, np.s_[7::8], axis=0).mean()
        return round(float((bv + bh) / (iv + ih + 1e-06)), 4)
    return {'hist_shift': hist_shift, 'ssim_gray_prev': ssim_gray_prev, 'highfreq_delta': highfreq_delta, 'blockiness_before': _blockiness(gray_a), 'blockiness_after': _blockiness(gray_b)}

def _aligned_edit_crops(branch: str, reference: Path, current: Path):
    """Build paired crops in aligned image coordinates."""
    import numpy as np
    if branch not in CROP_BRANCHES:
        return ({'applied': False, 'reason': 'branch_not_local'}, None, None)
    with Image.open(reference) as im:
        ref = np.asarray(im.convert('RGB'), dtype=np.uint8)
    with Image.open(current) as im:
        cur = np.asarray(im.convert('RGB'), dtype=np.uint8)
    aligned, cur = _align_input_to_output(ref, cur)
    diff = np.abs(aligned.astype(np.int16) - cur.astype(np.int16)).max(axis=2)
    ys, xs = np.where(diff > CROP_DIFF_THRESHOLD)
    meta = {'applied': False, 'branch': branch, 'diff_threshold': CROP_DIFF_THRESHOLD, 'reference_size': [int(ref.shape[1]), int(ref.shape[0])], 'output_size': [int(cur.shape[1]), int(cur.shape[0])], 'reference_resized': ref.shape != cur.shape}
    if not xs.size:
        meta['reason'] = 'no_pixel_difference'
        return (meta, None, None)
    raw = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    raw_area = (raw[2] - raw[0]) * (raw[3] - raw[1]) / (cur.shape[0] * cur.shape[1])
    meta.update({'diff_bbox': raw, 'diff_bbox_area_ratio': round(raw_area, 6), 'changed_pixels': int(xs.size)})
    if raw_area > CROP_MAX_BBOX_AREA:
        meta['reason'] = 'diff_bbox_exceeds_50_percent'
        return (meta, None, None)
    margin = max(8, round(max(raw[2] - raw[0], raw[3] - raw[1]) * 0.15))
    box = [max(0, raw[0] - margin), max(0, raw[1] - margin), min(cur.shape[1], raw[2] + margin), min(cur.shape[0], raw[3] + margin)]
    x0, y0, x1, y1 = box
    crops = []
    for arr in (aligned, cur):
        image = Image.fromarray(arr[y0:y1, x0:x1])
        long_side = max(image.size)
        target = 512 if long_side < 512 else min(long_side, 768)
        if target != long_side:
            scale = target / long_side
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BICUBIC)
        crops.append(image)
    meta.update({'applied': True, 'crop_bbox': box, 'display_size': list(crops[0].size)})
    return (meta, crops[0], crops[1])

def _labeled_image(image: Image.Image, label: str) -> tuple[str, str]:
    image = image.copy()
    image.thumbnail((1536, 1536))
    canvas = Image.new('RGB', (image.width, image.height + 32), 'white')
    canvas.paste(image, (0, 32))
    ImageDraw.Draw(canvas).text((8, 8), label, fill='black')
    buf = io.BytesIO()
    canvas.save(buf, format='JPEG', quality=90)
    return (base64.b64encode(buf.getvalue()).decode('ascii'), 'image/jpeg')

def _labeled(path: Path, label: str) -> tuple[str, str]:
    with Image.open(path) as source:
        image = source.convert('RGB')
    return _labeled_image(image, label)

def _seed_for(prompt_sha256: str, image_hashes: list[str]) -> int:
    return int(hashlib.sha256((prompt_sha256 + '|'.join(image_hashes)).encode()).hexdigest()[:8], 16)

def _ask_judge(client: LLMClient, prompt: str, images: list[tuple[str, str]], seed: int, schema: dict | None=None, max_tokens: int=JUDGE_MAX_TOKENS) -> tuple[str, str]:
    response = client.chat([{'role': 'user', 'content': prompt}], images=images, temperature=SAMPLING['temperature'], top_p=SAMPLING['top_p'], max_tokens=max_tokens, extra_payload={'top_k': SAMPLING['top_k'], 'seed': seed, 'chat_template_kwargs': {'enable_thinking': False}, **({'response_format': {'type': 'json_schema', 'json_schema': schema}} if schema else {})})
    content = response.content or ''
    if '</think>' in content:
        _, content = content.split('</think>', 1)
    if not content.strip():
        error = ValueError('empty judge response')
        error.raw, error.thinking = (content, '')
        raise error
    return (content, '')

def _judge_with_format_retry(client: LLMClient, prompt: str, images: list[tuple[str, str]], dim: str, seed: int=0, turn: int | None=None, required_entities: list[str] | None=None, current_bands: dict | None=None, edge_history: list[dict] | None=None, max_tokens: int=JUDGE_MAX_TOKENS, ledger_entity_ids: set[str] | None=None) -> tuple[dict, str, list[dict]]:
    """Retry invalid IF/Cons responses at most twice with unchanged sampling settings."""
    failed = []
    for attempt in range(3):
        query = prompt if attempt == 0 else prompt + '\nYour previous reply was rejected for this error: ' + failed[-1]['error'] + '. Re-evaluate the same images: inspect them, list the evidence, then return one complete valid JSON object with keys in the required order and scores that follow from your listed evidence (use only allowed values).'
        raw = thinking = ''
        try:
            raw, thinking = _ask_judge(client, query, images, seed + attempt, schema=JSON_SCHEMAS[dim], max_tokens=max_tokens)
            return (parse_answer(dim, raw, turn, required_entities, current_bands, edge_history, ledger_entity_ids), thinking, failed)
        except ValueError as exc:
            raw = getattr(exc, 'raw', raw)
            thinking = getattr(exc, 'thinking', thinking)
            failed.append({'error': str(exc), 'raw_response': raw[:12000], 'raw_truncated': len(raw) > 12000, 'thinking': thinking[:TRACE_LIMIT], 'thinking_truncated': len(thinking) > TRACE_LIMIT})
    error = ValueError(f"{dim} contract invalid after {len(failed)} attempts: {failed[-1]['error']}")
    error.failed_responses = failed
    raise error
VERSION = 'mter-bench/1.0'
