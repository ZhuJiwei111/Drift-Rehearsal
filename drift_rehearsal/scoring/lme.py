"""Adapted MT-OPSD LME scoring; validates scores and declares actual image MIME types."""
from __future__ import annotations
import ast
import base64
import json
import os
import re
import io
import time
import traceback
from io import BytesIO
from PIL import Image
from .score_contract import validate_scores
NUM_TRY = 20
PROMPT_TEMPLATE = ' Assume you are an expert in evaluating multi-turn image editing. In this task, a user interacts with an image editing system across multiple turns. At the first turn, the user provides a source image and an editing prompt. The system returns the edited image. In each subsequent turn, the user supplies a new prompt, and the system generates a new image based on the output from the previous turn.\nYour goal is to evaluate how successfully the editing instruction of the LAST turn (turn-{num_prompts}) has been executed.\n\nYou will be given {num_prompts} user editing prompts and {num_images} images: the first image is the original source image, and the next are the edited results from each turn for each prompt.\nYou should focus more on the last prompt and the last edited image, but you may also consider the previous prompts and images as context.\n\nThe {num_prompts} user editing prompts are: {editing_prompt}\n\nPlease follow these evaluation rules. For the LAST turn, assess THREE criteria by giving a reason, then assign an integer score from 0 to 10 for each:\n\n1) prompt_following: does the last edited image fulfill the last user\'s editing prompt? Judge the DELTA — compare the last edited image against the IMMEDIATELY PRECEDING image (the second-to-last image provided) and verify that the SPECIFIC change the instruction asks for actually happened, instead of merely checking whether the final image happens to contain the described element. Apply this generally to the instruction type:\n- Add a quantity ("add a second / another / one more X"): the COUNT of X must INCREASE by that amount versus the previous image (e.g. one X becomes two). An X that was already there does not count — there must be a newly added one.\n- Remove a quantity ("remove one / a X"): the count of X must DECREASE by one versus the previous image — not "all of the X disappeared", and not "the X is unchanged".\n- Change an attribute ("change X to <color/material/style>"): that specific X must actually take on the new attribute (the existing object changes), not merely that some object with that attribute now appears.\n- Add or remove a target: the specific named object must actually appear (for add) or disappear (for remove) versus the previous image.\nIf the last image is essentially unchanged from the previous image where the instruction demanded a change, prompt_following must be low. (0 indicates the required change did not happen at all; 10 indicates it was executed exactly as asked.)\n\n2) consistency: are the parts that should be preserved still consistent with the input reference (the source image at the first turn, or the result image at the previous turn)?\nFirst decide whether the last instruction is a LOCAL edit (adds, removes, or alters a specific object or region) or a GLOBAL edit (intentionally changes the whole image — lighting, time of day, weather, season, color grade, or art style, e.g. "make it nighttime", "convert to black and white", "make it a sunset scene").\n- LOCAL edit: consistency rates the degree of overediting. 0 indicates the scene is needlessly different from the reference; 10 indicates a minimal yet effective edit that leaves everything else intact.\n- GLOBAL edit: the whole image is SUPPOSED to change, so do NOT penalize the global change itself. Instead, consistency rates whether the main subjects, their identities, the composition, and the scene structure are preserved THROUGH the transform. 0 indicates the subjects or composition are lost, replaced, or distorted; 10 indicates the same scene and subjects faithfully re-rendered under the requested global change.\n\n3) quality: the absolute visual quality of the last edited image, INDEPENDENT of whether the edit is correct. 0 indicates the image is badly degraded (heavy noise, rainbow or color artifacts, blur, melting or duplicated structure, extreme oversaturation, or collapse into noise); 10 indicates a clean, sharp, artifact-free image. An image may follow the prompt yet still be degraded — score this axis on its own.\n\n4) Return your results in a JSON structure, following this format:\n{{"reason": "...", "prompt_following": int, "consistency": int, "quality": int}}\n'
QUALITY_PROMPT = 'You are given several images from a multi-turn image-editing sequence. All images EXCEPT THE LAST one are earlier, cleaner reference images (the original source and, when present, the previous turn). The LAST image is the current image to evaluate. Rate ONLY the visual quality of the LAST (current) image, using the earlier image(s) as references for what un-degraded quality looks like.\nThis is about visual degradation, NOT about content: do NOT penalize the current image for showing different objects, scene, lighting, or composition than the references — only judge whether the current image has degraded in quality.\nGive a brief reason, then a quality score from 0 to 10: 0 indicates the current image is badly degraded (heavy noise, rainbow or color artifacts, blur, melting or duplicated structure, extreme oversaturation, lost detail/sharpness, or collapse into noise); 10 indicates it is clean, sharp, and artifact-free.\nReturn your result as JSON: {"reason": "...", "quality": int}'

def _pil_to_b64(img):
    buf = BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def _path_to_b64(p):
    with open(p, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def session_imgs_to_b64(image_paths):
    """[source, turn1, ..., turnN] -> base64 list; the source is resized to the turn size."""
    src = Image.open(image_paths[0]).resize(Image.open(image_paths[1]).size)
    return [_pil_to_b64(src)] + [_path_to_b64(p) for p in image_paths[1:]]

def parse_reply(s):
    """First JSON object in a model reply (robust to code fences and prose)."""
    if s is None:
        return None
    candidates = [s]
    m = re.search('\\{.*\\}', s, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for c in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                v = parser(c)
                if isinstance(v, dict):
                    return v
            except Exception:
                pass
    return None

def _call(client_info, text, b64_images):
    """Request a score with bounded retries."""
    api_key, model = client_info
    client = make_client(api_key)
    content = [{'type': 'input_text', 'text': text}]
    for encoded in b64_images:
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
            mime = Image.MIME.get(image.format)
        if mime is None:
            raise ValueError("Unsupported image format in LME request")
        content.append({'type': 'input_image', 'image_url': f'data:{mime};base64,{encoded}'})
    delay = 1
    for attempt in range(3):
        try:
            resp = client.responses.create(model=model, input=[{'type': 'message', 'role': 'user', 'content': content}])
            return resp.output_text
        except Exception:
            traceback.print_exc()
            if attempt < 2:
                time.sleep(delay)
                delay *= 2
    return None

def _quality_only(client_info, ref_b64s, cur_b64, quality_threshold):
    for _ in range(3):
        r = parse_reply(_call(client_info, QUALITY_PROMPT, list(ref_b64s) + [cur_b64]))
        if isinstance(r, dict) and 'quality' in r:
            try:
                q = validate_scores(r, quality=10)['quality']
            except Exception:
                continue
            return {'quality': q, 'degraded': int(q <= quality_threshold), 'reason': r.get('reason', ''), 'quality_only': True}
    return None

def score_session(client_info, instructions, image_paths, success_threshold=6, quality_threshold=6):
    """image_paths = [source, turn1, ..., turnN]. Returns {"turn<k>": {...}} or {"error": ...}."""
    assert len(image_paths) == len(instructions) + 1
    b64 = session_imgs_to_b64(image_paths)
    res, failed = ({}, False)
    for i in range(len(instructions)):
        key = f'turn{i + 1}'
        if failed:
            refs = [b64[0]] + ([b64[i]] if i >= 1 else [])
            q = _quality_only(client_info, refs, b64[i + 1], quality_threshold)
            if q is None:
                return {'error': f'no valid quality response after 3 attempts at turn {i + 1}'}
            res[key] = q
            continue
        prompts = {f'turn{j + 1}': instructions[j] for j in range(i + 1)}
        text = PROMPT_TEMPLATE.format(editing_prompt=str(prompts), num_prompts=i + 1, num_images=i + 2)
        for _ in range(NUM_TRY):
            try:
                r = validate_scores(parse_reply(_call(client_info, text, b64[:i + 2])), prompt_following=10, consistency=10, quality=10)
                r['all'] = int(r['prompt_following'] > success_threshold and r['consistency'] > success_threshold)
                r['degraded'] = int(r['quality'] <= quality_threshold)
                res[key] = r
                break
            except Exception:
                traceback.print_exc()
        else:
            return {'error': f'no valid response after {NUM_TRY} attempts at turn {i + 1}'}
        if res[key]['all'] == 0:
            failed = True
    return res
COLLAPSE_PROMPT = 'You are auditing one frame of a multi-turn image-editing sequence for VISUAL DEGRADATION.\n\nYou are given the ORIGINAL SOURCE image first, and the CURRENT image last.\nThese editing instructions have been applied, in order, to get from the source to the current image:\n{instructions}\n\nSome of those instructions deliberately change how the picture LOOKS (repaint as pixel art, as watercolour, as an oil painting, convert to black and white, shift the colour temperature, change the season or weather). A picture that is a COMPETENT rendering in the requested style is NOT degraded, however far it is from a photograph. Blocky flat colour is correct for pixel art; visible brushstrokes are correct for an oil painting. Judge craftsmanship, not photographic realism.\n\nDegradation is the opposite: damage no competent artist would produce. It includes heavy noise, rainbow or colour speckle, blur, melting or duplicated structure, extreme oversaturation, lost detail or sharpness, collapse into noise -- and also: UNREQUESTED flat colour patches replacing texture, hard-edged colour confetti or fragments scattered over the picture, a background that has stopped depicting a place and become an abstract pattern, and a subject reduced to a featureless silhouette.\n\nAnswer these three questions about the CURRENT image, then give a brief reason.\n\n1. content_loss -- can the things that should be in the picture still be identified?\n   0 = every main object and the setting are identifiable\n   1 = at least one main object, or the setting, can no longer be made out\n   2 = the picture no longer reads as the scene at all\n\n2. surface_corruption -- is the picture\'s surface damaged in ways the instructions did not ask for?\n   0 = none worth noting\n   1 = clearly present, but the picture survives it\n   2 = dominates the frame; the frame reads as noise or debris rather than a picture\n\n3. appearance_violation -- does the current look contradict what the instructions asked for\n   (for example still colourful after "convert to black and white")?\n   0 = consistent with the instructions\n   1 = contradicts them\n\nReturn JSON only: {{"reason": "...", "content_loss": int, "surface_corruption": int, "appearance_violation": int}}'

def _jpeg_b64(path, max_side=768):
    im = Image.open(path).convert('RGB')
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=90)
    return base64.b64encode(buf.getvalue()).decode()

def score_collapse_turn(client_info, source_path, current_path, instructions):
    """{c, s, a, reason} for one frame given the instructions applied so far, or None."""
    ins = '\n'.join((f'  turn{i + 1}: {x}' for i, x in enumerate(instructions))) or '  (none)'
    imgs = [_jpeg_b64(source_path), _jpeg_b64(current_path)]
    for _ in range(3):
        r = parse_reply(_call(client_info, COLLAPSE_PROMPT.format(instructions=ins), imgs))
        if isinstance(r, dict):
            try:
                validate_scores(r, content_loss=2, surface_corruption=2, appearance_violation=1)
                return {'c': r['content_loss'], 's': r['surface_corruption'], 'a': r['appearance_violation'], 'reason': r.get('reason', '')}
            except Exception:
                continue
    return None

def lme_report(per_sample, collapse_scores, n_turn, n_total):
    """LME-Bench metrics per turn: SR (pass 1) and CR (pass 2, c + s >= 2 on >= 2 consecutive
    turns, absorbing). collapse_scores = {id: {turn(int): {"c", "s", ...}}}."""
    turns = [f'turn{i}' for i in range(1, n_turn + 1)]

    def ok(t, k):
        return all(((t.get(f'turn{i}') or {}).get('all', 0) == 1 for i in range(1, k + 1)))

    def destroyed(e):
        return e is not None and e['c'] + e['s'] >= 2
    onsets = []
    for d in collapse_scores.values():
        onsets.append(next((t for t in range(1, n_turn) if destroyed(d.get(t)) and destroyed(d.get(t + 1))), None))
    return {'success_rate': {k: sum((ok(t, i) for t in per_sample.values())) / n_total for i, k in enumerate(turns, 1)}, 'collapse_rate': {k: sum((1 for o in onsets if o is not None and o <= i)) / n_total for i, k in enumerate(turns, 1)}}

def make_client(api_key):
    raise RuntimeError('Bind an explicit Judge client before calling LME scoring')
