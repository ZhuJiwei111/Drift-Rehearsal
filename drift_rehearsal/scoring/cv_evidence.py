from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image
from .pixel_evidence import DINO_INPUT, _resize_for, compute_pixel_evidence
REQUIRED_CV_KEYS = ('changed_ratio', 'dino_sim_prev', 'dino_sim_source')

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _valid_record(record: dict, base_id: str, turn: int, instruction: str, previous: Path, current: Path) -> bool:
    if record.get('base_id') != base_id or record.get('turn') != turn or record.get('prompt') != instruction:
        return False
    evidence = record.get('evidence')
    if not isinstance(evidence, dict):
        return False
    for key in REQUIRED_CV_KEYS:
        value = evidence.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)):
            return False
    return file_sha256(previous) == record.get('input_sha256') and file_sha256(current) == record.get('output_sha256')

def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def valid_chain_records(path: Path, base_id: str, prompts: list[str], source: Path, turns: list[Path], encoder_identity: dict) -> list[dict] | None:
    """Reuse a complete chain only when its model and image bindings match."""
    try:
        records = _read_records(path)
    except (OSError, json.JSONDecodeError):
        return None
    by_turn = {}
    for record in records:
        turn = record.get('turn')
        if isinstance(turn, int) and turn not in by_turn:
            by_turn[turn] = record
    ordered = []
    for turn, (instruction, current) in enumerate(zip(prompts, turns), 1):
        previous = source if turn == 1 else turns[turn - 2]
        record = by_turn.get(turn)
        if record is None or record.get('encoder_identity') != encoder_identity or not _valid_record(record, base_id, turn, instruction, previous, current):
            return None
        ordered.append(record)
    return ordered if len(ordered) == len(turns) else None

def write_chain_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(''.join((json.dumps(record, ensure_ascii=False) + '\n' for record in records)))
    os.replace(temporary, path)

class DinoEncoder:

    def __init__(self, device: str='cuda', model_path=None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device
        self.dtype = torch.float32 if device.startswith('cpu') else torch.float16
        path = model_path or dino_model_path()
        if not (Path(path) / 'config.json').is_file():
            raise FileNotFoundError(f'DINOv2 weights not found: {path}')
        self.model = AutoModel.from_pretrained(path, dtype=self.dtype, local_files_only=True).to(device).eval()
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, images: list[np.ndarray], keys: list[str]) -> list[np.ndarray]:
        pending = {key: image for key, image in zip(keys, images) if key not in self.cache}
        if pending:
            pixels = np.stack([_resize_for(image, DINO_INPUT) for image in pending.values()])
            tensor = self.torch.from_numpy(pixels).to(self.device)
            tensor = tensor.permute(0, 3, 1, 2).float() / 255.0
            with self.torch.inference_mode():
                output = self.model(pixel_values=((tensor - self.mean) / self.std).to(self.dtype))
                cls = output.last_hidden_state[:, 0]
                cls = self.torch.nn.functional.normalize(cls.float(), dim=-1)
            for key, embedding in zip(pending, cls.cpu().numpy()):
                self.cache[key] = embedding
        return [self.cache[key] for key in keys]

class ChainEvidenceBuilder:
    """Build and cache per-chain pixel and DINO evidence."""

    def __init__(self, root: Path, device: str='cuda', encoder_factory=None, model_identity=None):
        self.root = Path(root)
        self.device = device
        if encoder_factory is None:
            model_path = Path(dino_model_path()).resolve()
            model_identity = dino_model_identity(model_path)
            self.encoder_factory = lambda: DinoEncoder(device, model_path)
        else:
            if model_identity is None:
                raise ValueError("An injected encoder requires an explicit model_identity")
            self.encoder_factory = encoder_factory
        self.encoder_identity = {"model": model_identity, "device": device,
                                 "preprocessing": "rgb-area224-imagenet-v1"}

        self._encoder = None

    @staticmethod
    def chain_path(root: Path, method: str, index: int) -> Path:
        return Path(root) / method / f'{index:03d}.jsonl'

    def _existing(self, path: Path, method: str, base_id: str, prompts: list[str], source: Path, turns: list[Path]) -> tuple[list[dict] | None, str]:
        records = valid_chain_records(path, base_id, prompts, source, turns, self.encoder_identity)
        return (records, 'reused') if records is not None else (None, 'missing')

    def inspect(self, method: str, index: int, base_id: str, prompts: list[str], source: Path, turns: list[Path]) -> dict:
        path = self.chain_path(self.root, method, index)
        records, status = self._existing(path, method, base_id, prompts, source, turns)
        return {'path': path, 'ready': records is not None, 'status': status}

    def ensure(self, method: str, index: int, base_id: str, prompts: list[str], source: Path, turns: list[Path], *, image_references=None) -> dict:
        path = self.chain_path(self.root, method, index)
        paths = [source, *turns]
        references = image_references if image_references is not None else [str(p.resolve()) for p in paths]
        if len(references) != len(paths):
            raise ValueError("Image references must cover the source and every turn")
        records, status = self._existing(path, method, base_id, prompts, source, turns)
        generated = records is None
        if generated:
            images = []
            for image_path in paths:
                with Image.open(image_path) as image:
                    images.append(np.asarray(image.convert('RGB'), dtype=np.uint8))
            keys = [file_sha256(image_path) for image_path in paths]
            if self._encoder is None:
                self._encoder = self.encoder_factory()
            embeddings = self._encoder.embed(images, keys)
            records = []
            for turn, instruction in enumerate(prompts, 1):
                evidence = compute_pixel_evidence(images[turn - 1], images[turn], turn=turn)
                evidence['dino_sim_prev'] = round(float(embeddings[turn - 1] @ embeddings[turn]), 4)
                evidence['dino_sim_source'] = round(float(embeddings[0] @ embeddings[turn]), 4)
                records.append({'encoder_identity': self.encoder_identity, 'base_id': base_id, 'turn': turn, 'prompt': instruction, 'input_sha256': keys[turn - 1], 'output_sha256': keys[turn], 'evidence': evidence})
        changed = generated
        for turn, record in enumerate(records, 1):
            for key, reference in (('input_image', references[turn - 1]), ('output_image', references[turn])):
                if record.get(key) != reference:
                    record[key] = reference
                    changed = True
        if changed:
            write_chain_records(path, records)
        if generated and valid_chain_records(path, base_id, prompts, source, turns, self.encoder_identity) is None:
            raise RuntimeError(f'generated CV evidence failed validation: {path}')
        return {'path': path, 'status': 'generated' if generated else status, 'turns': len(records)}

def dino_model_path():
    path = os.environ.get('DINOV2_MODEL_PATH')
    if not path:
        raise ValueError('Set DINOV2_MODEL_PATH to a local DINOv2-base directory')
    return path

def dino_model_identity(root):
    """Bind cached embeddings to the actual local model configuration and weights."""
    root = Path(root)
    config = root / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"DINOv2 configuration not found: {config}")
    weights = sorted(root.glob("*.safetensors"))
    if not weights:
        weights = sorted(root.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"DINOv2 weights not found: {root}")
    files = [config, *weights, *sorted(root.glob("*.index.json"))]
    return {path.name: file_sha256(path) for path in files}
