"""Evaluate all MTER turns using instruction, consistency and quality rules."""
from __future__ import annotations
import argparse, copy, hashlib, json, os
from pathlib import Path
from .results import generation_paths, image_references
from .data import PACKAGE_ROOT, load_tasks, select_tasks
from .transport import LLMClient, add_judge_options
from .evaluation_log import EvaluationLog
from .scoring import rubric as rubric
from .scoring import if_cons, quality
from .scoring.ledger import instruction_sha
from .scoring.quality import validate_quality_contract
from .scoring.quality import prepare_quality_input

def load_ledger(benchmark, task):
    root = Path(benchmark).resolve()
    p = root / task.get('requirements_file', f"requirements/{task['index']:03d}.json")
    if not p.resolve().is_relative_to(root):
        raise ValueError('Requirement file must be inside the benchmark directory')
    ledger = json.loads(p.read_text())
    if ledger['instruction_sha256'] != instruction_sha(task['context']):
        raise ValueError('Requirement ledger differs from execution instructions: ' + str(p))
    if len(ledger['turns']) != len(task['context']) + 1:
        raise ValueError('Incomplete requirement ledger: ' + str(p))
    if ledger['source_sha256'] != rubric._sha(Path(benchmark) / task['image']):
        raise ValueError('Requirement ledger source image differs: ' + str(p))
    return ledger

def quality_cell(client, row, cached=None):
    prompt, content, schema, inputs, quotes = quality.quality_request(row)
    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    image_hashes = [rubric._sha(Path(row["image"]))]
    seed = rubric._seed_for(prompt_sha256, image_hashes)
    payload = {'model': client.model, 'messages': [{'role': 'user', 'content': content + [quality.text(prompt)]}], **rubric.SAMPLING, 'seed': seed, 'max_tokens': 16384, 'chat_template_kwargs': {'enable_thinking': False}, 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'quality_material_first', 'schema': schema}}}
    expected = dict(method=row['method'], index=row['index'], turn=row['turn'],
                    dimension='quality', seed=seed, prompt_sha256=prompt_sha256, image_hashes=image_hashes)
    if cached is not None:
        check_cached(cached, expected)
        raw = cached['raw_response']
    else:
        raw = client.complete(payload).content
    validate_quality_contract(json.loads(raw), quotes)
    result = rubric.parse_answer('quality', raw, turn=row['turn'], current_bands=row['bands']['current'], edge_history=row['previous_bands'])
    if cached is not None:
        if result != cached['result']:
            raise ValueError("Cached Quality result differs from its validated response")
        return copy.deepcopy(cached)
    return dict(**expected, result=result, passed=result['score'] >= 3, raw_response=raw)

def check_cached(record, expected):
    for key in ('method', 'index', 'turn', 'dimension', 'seed', 'prompt_sha256', 'image_hashes'):
        if record.get(key) != expected[key]:
            raise ValueError("Cached cell differs from current request: " + key)

def score_chain(task, source, images, ledger, cv_rows, client, method, *, cv_evidence_path=None, cached=None):
    """Score each dimension at every turn."""
    violations = {}
    edge_history = []
    cached = cached or {}
    for turn, (instruction, current) in enumerate(zip(task['context'], images), 1):
        previous = source if turn == 1 else images[turn - 2]
        history = task['context'][:turn]
        for dimension in ('if', 'cons'):
            request = if_cons.build_request(method=method, index=task['index'], turn=turn, instruction=instruction, history=history, source=source, previous=previous, current=current, ledger=ledger, cv_record=cv_rows[turn - 1], dimension=dimension, cv_evidence_path=cv_evidence_path)
            previous_record = cached.get((task['index'], turn, dimension))
            if previous_record is None:
                record, updated = if_cons.score_request(request, client, violations)
            else:
                check_cached(previous_record, request['record'])
                record = copy.deepcopy(previous_record)
                record['result'] = rubric.parse_answer(dimension, json.dumps(record['result']), turn,
                    request['required_entities'] if dimension == 'cons' else None,
                    ledger_entity_ids=request['ledger_entity_ids'] if dimension == 'cons' else None)
                updated = copy.deepcopy(violations)
                if dimension == 'cons':
                    for item in record['result']['evidence']:
                        item.pop('first_violated_turn', None)
                    rubric.mark_violation_onset(record['result']['evidence'], updated, turn)
                    if cv_evidence_path is not None:
                        record['cv_evidence_path'] = str(Path(cv_evidence_path).resolve())
            if dimension == 'cons':
                violations = updated
            yield record
        branch = rubric.classify_prompt(instruction)['rubric_branch']
        edges = {'source': rubric._edge_bands(source), 'current': rubric._edge_bands(current)}
        matched = rubric.match_edge_band_history(edge_history, edges['current'])
        row = prepare_quality_input(method=method, index=task['index'], turn=turn, current=current, history=history, branch=branch, edges=edges, matched=matched)
        previous_record = cached.get((task['index'], turn, 'quality'))
        record = quality_cell(client, row) if previous_record is None else quality_cell(client, row, cached=previous_record)
        edge_history = rubric.advance_edge_band_history(record['result'].get('edge_band_judgments', []), matched, edges['current'], turn)
        yield record

def summarize(records, tasks):
    cells = {}
    for record in records:
        key = (record['index'], record['turn'], record['dimension'])
        result = record.get('result')
        if key in cells or record.get('error') or (not isinstance(result, dict)):
            raise ValueError('Duplicate or technically invalid Judge cell')
        score = result.get('score')
        if type(score) is not int or not 0 <= score <= 4:
            raise ValueError('Invalid Judge score')
        cells[key] = score
    expected = {(t['index'], k, d) for t in tasks for k in range(1, len(t['context']) + 1) for d in rubric.DIMS}
    if set(cells) != expected:
        raise ValueError('Incomplete evaluation; technical gaps are not model failures')
    if len({len(t['context']) for t in tasks}) != 1:
        raise ValueError('Aggregate chains of equal length')
    turns = len(tasks[0]['context'])
    curve = []
    for k in range(1, turns + 1):
        successes = sum((all((cells[t['index'], j, d] >= 3 for j in range(1, k + 1) for d in rubric.DIMS)) for t in tasks))
        curve.append(dict(turn=k, success=successes, denominator=len(tasks), rate=successes / len(tasks)))
    return dict(chains=len(tasks), turns=turns, dimension_pass_rates={d: sum((v >= 3 for (i, k, dim), v in cells.items() if dim == d)) / (len(tasks) * turns) for d in rubric.DIMS}, cumulative_success=curve)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, default=PACKAGE_ROOT / 'MTERBenchmark')
    p.add_argument('--tasks-file', type=Path, help='Task file relative to --benchmark')
    p.add_argument('--generated', type=Path, required=True, help='PNG chain directory or Parquet dataset root')
    p.add_argument('--split', help='Method split in the Parquet result dataset')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--api-url', required=True, help='Explicit OpenAI-compatible /v1 or /chat/completions URL')
    p.add_argument('--judge-model', required=True)
    p.add_argument('--dino-model', type=Path, required=True)
    p.add_argument('--cv-device', default='cpu')
    p.add_argument('--indices', nargs='+', type=int)
    p.add_argument('--method', default=None)
    add_judge_options(p)
    p.add_argument('--resume', action='store_true', help='Reuse validated cells in the same output directory')
    a = p.parse_args(argv)
    a.method = a.method or a.split or a.generated.name
    tasks = select_tasks(load_tasks(a.benchmark, tasks_file=a.tasks_file), a.indices)
    with generation_paths(a.generated, tasks, split=a.split) as image_paths:
        inputs = [(t, image_paths[t['index']], load_ledger(a.benchmark, t)) for t in tasks]
        os.environ['DINOV2_MODEL_PATH'] = str(a.dino_model.resolve())
        from .scoring.cv_evidence import ChainEvidenceBuilder
        builder = ChainEvidenceBuilder(a.output / 'cv', device=a.cv_device)
        client = LLMClient('openai', a.judge_model, api_url=a.api_url,
                           profile=a.judge_profile, config=a.judge_config)
        description = {
            'format': 1, 'method': a.method, 'rubric_version': rubric.VERSION,
            'judge': client.describe(), 'cv_encoder': builder.encoder_identity,
            'tasks': [
                {'index': task['index'], 'instructions': task['context'],
                 'source': rubric._sha(a.benchmark / task['image']),
                 'ledger': hashlib.sha256(json.dumps(ledger, sort_keys=True).encode()).hexdigest(),
                 'images': [rubric._sha(image) for image in images]}
                for task, images, ledger in inputs
            ],
        }
        expected = [(task['index'], turn, dim) for task in tasks
                    for turn in range(1, len(task['context']) + 1) for dim in rubric.DIMS]
        with EvaluationLog(a.output, description, expected, resume=a.resume) as log:
            cached = {(r['index'], r['turn'], r['dimension']): r for r in log.records}
            records = []
            for task, images, ledger in inputs:
                source = a.benchmark / task['image']
                receipt = builder.ensure(a.method, task['index'], str(task['index']), task['context'], source, images,
                                         image_references=image_references(a.generated, a.split, task['index'], source, images))
                cv_rows = [json.loads(line) for line in receipt['path'].read_text().splitlines()]
                for record in score_chain(task, source, images, ledger, cv_rows, client, a.method,
                                          cv_evidence_path=receipt['path'], cached=cached):
                    key = (record['index'], record['turn'], record['dimension'])
                    if key not in cached:
                        record['judge_config'] = {
                            'rubric_defaults': record.get('judge_config', {}),
                            'request': copy.deepcopy(client.last_request_settings),
                        }
                        log.append(record)
                    records.append(record)
                print(json.dumps({'index': task['index'], 'scored_turns': len(images)}), flush=True)
            result = summarize(records, tasks)
            result['judge_model'] = a.judge_model
            result['judge'] = client.describe()
            (a.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')

if __name__ == '__main__':
    main()
