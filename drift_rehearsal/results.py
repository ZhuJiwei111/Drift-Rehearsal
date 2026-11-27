"""Read image-only Parquet result splits or newly generated PNG chains."""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from .data import turn_paths

RESULT_SPLITS = {
    "qwen_image_edit": "Qwen-Image-Edit",
    "freqedit": "FreqEdit",
    "vae_lfa": "VAE-LFA",
    "mt_opsd": "MT-OPSD",
    "mt_forcing": "MT Forcing",
    "nano_banana_2": "Nano Banana 2",
    "drift_rehearsal": "Drift Rehearsal",
}
IMAGE_COLUMNS = tuple(f"turn_{k}_image" for k in range(12))
COLUMNS = ("id", *IMAGE_COLUMNS)

def result_shards(root, split):
    root = Path(root)
    if not split or any(not (c.isalnum() or c == "_") for c in split):
        raise ValueError("Invalid result split name")
    files = sorted((root / "data").glob(split + "-*.parquet"))
    if not files:
        raise FileNotFoundError("No Parquet shards for split: " + split)
    return files

def result_rows(root, split, indices=None):
    """Yield embedded image bytes without decoding, re-encoding or Hub access."""
    import pyarrow.parquet as pq
    wanted = None if indices is None else set(indices)
    seen = set()
    for file in result_shards(root, split):
        with pq.ParquetFile(file) as parquet:
            if tuple(parquet.schema_arrow.names) != COLUMNS:
                raise ValueError("Expected id and twelve image columns: " + str(file))
            for group in range(parquet.num_row_groups):
                ids = parquet.read_row_group(group, columns=["id"], use_threads=False).column(0).to_pylist()
                if any(type(index) is not int or index in seen for index in ids) or len(ids) != len(set(ids)):
                    raise ValueError("Invalid or duplicate result IDs: " + str(file))
                seen.update(ids)
                if wanted is not None and not wanted.intersection(ids):
                    continue
                for row in parquet.read_row_group(group, use_threads=False).to_pylist():
                    if wanted is not None and row["id"] not in wanted:
                        continue
                    for name in IMAGE_COLUMNS:
                        image = row[name]
                        if not isinstance(image, dict) or image.get("path") is not None or not isinstance(image.get("bytes"), bytes):
                            raise ValueError("Result images must contain embedded bytes: " + str(file))
                    yield row
    if wanted is not None and not wanted.issubset(seen):
        raise ValueError("Missing result IDs: " + str(sorted(wanted - seen)))

def stream_results(root, split, indices=None):
    """Stream Hugging Face Image rows using a reader safe to stop before exhaustion."""
    from datasets import Features, Image, IterableDataset, Value
    features = Features({"id": Value("int64"), **{name: Image() for name in IMAGE_COLUMNS}})
    return IterableDataset.from_generator(
        result_rows,
        gen_kwargs={"root": str(root), "split": split, "indices": indices},
        features=features,
    )

def image_references(root, split, index, source, turns):
    """Persist original file locations or embedded image coordinates, never extraction paths."""
    references = [str(Path(source).resolve())]
    if split is None:
        return references + [str(Path(path).resolve()) for path in turns]
    return references + [
        {"dataset": str(Path(root).resolve()), "split": split, "id": index, "column": column}
        for column in IMAGE_COLUMNS
    ]

@contextmanager
def generation_paths(root, tasks, split=None):
    """Expose selected result images as temporary PNG files for image evaluators."""
    root = Path(root)
    if not (root / "data").is_dir():
        if split is not None:
            raise ValueError("--split requires a Parquet result dataset")
        yield {t["index"]: turn_paths(root, t["index"], len(t["context"])) for t in tasks}
        return
    if split is None:
        raise ValueError("Parquet results require --split")
    if any(len(t["context"]) != len(IMAGE_COLUMNS) for t in tasks):
        raise ValueError("Parquet result splits contain twelve-turn chains")
    with TemporaryDirectory(prefix="mter-result-images-") as temp:
        output = Path(temp)
        paths = {}
        for row in result_rows(root, split, [t["index"] for t in tasks]):
            directory = output / str(row["id"])
            directory.mkdir()
            images = []
            for turn, name in enumerate(IMAGE_COLUMNS, 1):
                path = directory / f"turn{turn}.png"
                path.write_bytes(row[name]["bytes"])
                images.append(path)
            paths[row["id"]] = images
        yield paths
