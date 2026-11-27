"""Adapted MSE evaluation with strict integer-score validation."""
from __future__ import annotations
import ast
import json
import math
from .score_contract import validate_scores
PROMPT_TEMPLATE = ' Assume you are an expert in evaluating multi-turn image editing. In this task, a user interacts with an image editing system across multiple turns. At the first turn, the user provides a source image and an editing prompt. The system returns the edited image. In each subsequent turn, the user supplies a new prompt, and the system generates a new image based on the output from the previous turn.\nYour goal is to evaluate how successfully the editing instruction of the LAST turn (turn-{num_prompts}) has been executed.\n\nYou will be given {num_prompts} user editing prompts and {num_images} images: the first image is the original source image, and the next are the edited results from each turn for each prompt.\nYou should focus more on the last prompt and the last edited image, but you may also consider the previous prompts and images as context.\n\nThe {num_prompts} user editing prompts are: {editing_prompt}\n\nPlease follow these evaluation rules:\n1) Last-turn Evaluation: For the last turn, you should first assess the result based on two criteria by giving a reason: 1) prompt_following, does the last edited image fulfill the last user’s editing prompt? 2) consistency: Are the untouched parts of the last result image consistent with the input reference (the source image at the first turn, or the result image at the previous turn)?\n2) Scoring: Based on the reason, you assign scores for "prompt_following" and "consistency".\nFrom scale 0 to 10:\nA "prompt_following" score from 0 to 10 will be given based on the editing success of prompt following. (0 indicates that the scene in the last edited image does not follow the last editing instruction at all. 10 indicates that the scene in the last edited image follow the last editing instruction perfectly.)\nA "consistency" score from 0 to 10 will rate the degree of overediting in the last edited image. (0 indicates that the scene in the last edited image is completely different from the original. 10 indicates that the last edited image can be recognized as a minimal edited yet effective version of original.)\n\n3) Return your results in a JSON structure, following this format:\n{{"reason": "...", "prompt_following": int, "consistency": int}}\n'

def parse_mixed_string(s):
    """Parse a model response."""
    if s is None:
        return None
    if isinstance(s, dict):
        return s
    s = s.strip('```json').strip('```')
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        pass
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    return None

def eval_example(judge, prompts, images_turns, src_img, succ_thr, mode='full'):
    """Evaluate MSE with full instruction and image history."""
    eval_res = {}
    turn_imgs = images_turns
    src = src_img.resize(turn_imgs[0].size)
    for i_turn in range(len(prompts)):
        prompts_pre = {f'turn{j + 1}': p for j, p in enumerate(prompts[:i_turn + 1])}
        imgs = [src] + turn_imgs[:i_turn + 1]
        text = PROMPT_TEMPLATE.format(editing_prompt=str(prompts_pre), num_prompts=len(prompts_pre), num_images=len(imgs))
        text = PROMPT_TEMPLATE.format(editing_prompt=str(prompts_pre), num_prompts=len(prompts_pre), num_images=len(imgs))
        r, err = (None, None)
        for _attempt in range(3):
            try:
                r = validate_scores(judge(text, imgs), prompt_following=10, consistency=10)
                r['all'] = int(r['prompt_following'] > succ_thr and r['consistency'] > succ_thr)
                break
            except Exception as e:
                err = e
                r = None
        if r is None:
            return {'error': f'turn{i_turn + 1}: {type(err).__name__}: {err}'}
        eval_res[f'turn{i_turn + 1}'] = r
        if r['all'] == 0:
            break
    return eval_res

def aggregate(all_res, n_all, n_turn):
    """Aggregate per-turn metrics over the full evaluated sample count.

    The denominator is n_all at every turn. Evaluation stops after a chain
    fails, and its unscored later turns contribute zero to the aggregate.
    """
    report = {}
    for t in range(1, n_turn + 1):
        pf, c, succ, ov = ([], [], [], [])
        for res in all_res:
            r = res.get(f'turn{t}')
            if r is None:
                continue
            pf.append(r['prompt_following'])
            c.append(r['consistency'])
            succ.append(r['all'])
            ov.append(math.sqrt(r['prompt_following'] * r['consistency']))
        report[f'turn{t}'] = {'success_rate': sum(succ) / n_all, 'prompt_following': sum(pf) / n_all, 'consistency': sum(c) / n_all, 'overall': sum(ov) / n_all}
    return report
