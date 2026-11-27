"""Quality inputs, image views, response schema and validation."""
from __future__ import annotations
import base64
import io
from functools import lru_cache
from pathlib import Path
from PIL import Image

FIELDS = ("material_checks", "evidence", "edge_band_judgments", "rationale", "technical", "aesthetic")

MATERIAL_FIELDS = ("region", "visible_structure", "assessment", "severity", "basis", "style_quote")

ASSESSMENTS = ("plausible", "defect", "authorized_simplification", "uncertain")

def quality_schema(allowed_quotes):
    branches = []
    for assessment in ASSESSMENTS:
        if assessment == "authorized_simplification" and not allowed_quotes:
            continue
        fields = {
            "region": {"type": "string", "minLength": 1},
            "visible_structure": {"type": "string", "minLength": 1},
            "assessment": {"type": "string", "enum": [assessment]},
            "severity": {"type": "string", "enum": ["minor", "major"] if assessment == "defect" else ["none"]},
            "basis": {"type": "string", "minLength": 1},
            "style_quote": ({"type": "string", "enum": list(allowed_quotes)} if assessment == "authorized_simplification"
                            else {"type": ["string", "null"], "enum": [None, *allowed_quotes]}),
        }
        branches.append({"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False})
    material = {"type": "array", "items": {"anyOf": branches}, "minItems": 1, "maxItems": 4}
    properties = {'evidence': {'type': 'array',
              'items': {'type': 'object',
                        'properties': {'axis': {'enum': ['technical', 'aesthetic']},
                                       'severity': {'enum': ['none', 'minor', 'major']},
                                       'observation': {'type': 'string'}},
                        'required': ['axis', 'severity', 'observation'],
                        'additionalProperties': False}},
 'edge_band_judgments': {'type': 'array',
                         'items': {'type': 'object',
                                   'properties': {'side': {'enum': ['top',
                                                                    'bottom',
                                                                    'left',
                                                                    'right']},
                                                  'severity': {'enum': ['none', 'minor', 'major']},
                                                  'observation': {'type': 'string'}},
                                   'required': ['side', 'severity', 'observation'],
                                   'additionalProperties': False}},
 'rationale': {'type': 'string'},
 'technical': {'type': 'integer', 'minimum': 0, 'maximum': 4},
 'aesthetic': {'type': 'integer', 'minimum': 0, 'maximum': 4}}
    return {"type": "object", "properties": {"material_checks": material, **properties},
            "required": list(FIELDS), "additionalProperties": False}

def validate_quality_contract(raw, allowed_quotes):
    if not isinstance(raw, dict) or tuple(raw) != FIELDS:
        raise ValueError("Quality fields must be ordered: " + ", ".join(FIELDS))
    checks = raw["material_checks"]
    if not isinstance(checks, list) or not 1 <= len(checks) <= 4:
        raise ValueError("Quality requires one to four current-image material observations")
    for item in checks:
        if not isinstance(item, dict) or set(item) != set(MATERIAL_FIELDS):
            raise ValueError("Invalid material observation fields")
        for key in ("region", "visible_structure", "basis"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError("Missing material observation: " + key)
        if item["assessment"] not in ASSESSMENTS:
            raise ValueError("Invalid material assessment")
        quote = item["style_quote"]
        if quote is not None and quote not in allowed_quotes:
            raise ValueError("Unauthorized style quote")
        if item["assessment"] == "authorized_simplification" and quote not in allowed_quotes:
            raise ValueError("Authorized simplification requires an exact applicable style quote")
        if item["assessment"] == "defect":
            if item["severity"] not in ("minor", "major"):
                raise ValueError("Material defect requires minor or major severity")
            limit = 3 if item["severity"] == "minor" else 2
            if type(raw["technical"]) is not int or raw["technical"] > limit:
                raise ValueError("Material defect contradicts technical score")
            if not isinstance(raw["evidence"], list) or not any(
                isinstance(e, dict) and e.get("axis") == "technical" and e.get("severity") == item["severity"]
                for e in raw["evidence"]
            ):
                raise ValueError("Material defect must also appear in technical evidence")
        elif item["severity"] != "none":
            raise ValueError("Nondefect material observations require severity none")
    return raw

def fixed_detail_boxes(width, height):
    """Two content-independent overlapping native-pixel views cover the frame."""
    middle = width // 2
    overlap = max(1, width // 10)
    return [(0, 0, min(width, middle + overlap), height), (max(0, middle - overlap), 0, width, height)]

def representation_quotes(history):
    """Literal medium instructions only; color/light/weather never licenses texture."""
    import re
    action = '^\\s*(?:convert|turn|transform|render|redraw|paint|apply)\\b.*\\b(?:image|scene|photo(?:graph)?|picture)\\b'
    medium = '\\b(?:illustration|pixel[- ]art|cyberpunk|(?:vintage|retro)(?:[- ]color)?[- ]film|color[- ]film|(?:realistic[- ])?photographic|photorealis(?:m|tic)|3d[- ]render(?:ing)?|watercolou?r|oil[- ]painting|colored[- ]pencil|picture[- ]book|line[- ]art|cartoon|sketch|anime|animated[- ]film|comic|claymation|gouache|printmaking|paper[- ]cut|ukiyo[- ]e|gongbi|landscape[- ]painting|poster)\\b'
    look = (r"^\s*give\s+(?:the\s+)?(?:(?:whole|entire)\s+)?"
            r"(?:image|scene|photo(?:graph)?|picture|street)\b.*"
            + medium + r".*\b(?:look|style)\b")
    matches = [s for s in history if
               (re.search(action, s, re.I) and re.search(medium, s, re.I))
               or re.search(look, s, re.I)]
    return matches[-1:]

def texture_effect_history(history):
    """Keep explicit grain requests and subsequent updates in chronological context."""
    import re
    events = []
    for turn, instruction in enumerate(history, 1):
        named_effect = re.search(r"\bfilm[- ]grain\b", instruction, re.I)
        grain_update = events and re.search(r"\bgrain(?:y)?\b", instruction, re.I)
        medium_update = events and representation_quotes([instruction])
        if named_effect or grain_update or medium_update:
            events.append({"turn": turn, "instruction": instruction})
    return events

def prepare_quality_input(*, method, index, turn, current, history, branch, edges, matched):
    return {"method":method,"index":index,"turn":turn,"image":str(current),
            "instructions":history,"branch":branch,
            "bands":edges,"previous_bands":matched}

@lru_cache(maxsize=32)
def image_block(path):
    return {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(Path(path).read_bytes()).decode()}}

def crop_block(path,box):
    with Image.open(path) as image:
        buffer=io.BytesIO()
        image.convert("RGB").crop(box).save(buffer,format="PNG")
    return {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()}}

def text(value):
    return {"type":"text","text":value}

def quality_request(row):
    from . import rubric
    history=row["instructions"]
    current=row["image"]
    edges=row["bands"]
    quotes=representation_quotes(history)
    prompt=rubric.prompt_for("quality",history[-1],history,row["branch"],{},
                             edges=edges,edge_history=row["previous_bands"])
    with Image.open(current) as image:
        boxes=fixed_detail_boxes(*image.size)
    content=[text("CURRENT_FULL"),image_block(current)]
    inputs=[{"role":"CURRENT_FULL","path":current}]
    for name,box in zip(["CURRENT_DETAIL_LEFT","CURRENT_DETAIL_RIGHT"],boxes):
        content.extend([text(name),crop_block(current,box)])
        inputs.append({"role":name,"path":current,"native_crop":box})
    schema=quality_schema(quotes)
    return prompt,content,schema,inputs,quotes
