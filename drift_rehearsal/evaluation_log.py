"""Durable evaluation output with input binding and single-writer resume."""
import json
import os
from pathlib import Path
from filelock import FileLock, Timeout

class EvaluationLog:
    def __init__(self, output, description, expected, resume=False):
        self.output = Path(output)
        self.description = description
        self.expected = expected
        self.resume = resume
        self.records = []
        self.stream = None
        self.lock = FileLock(str(self.output) + ".lock", timeout=0)

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.lock.acquire()
        except Timeout as exc:
            raise ValueError("Another evaluation is writing to this output directory") from exc
        try:
            header = self.output / "evaluation.json"
            scores = self.output / "scores.jsonl"
            occupied = self.output.exists() and any(self.output.iterdir())
            if occupied:
                if not self.resume:
                    raise ValueError("Choose a fresh evaluation output directory, or use --resume")
                if not header.is_file():
                    raise ValueError("Cannot resume: evaluation.json is missing; use a fresh output directory")
                if json.loads(header.read_text()) != self.description:
                    raise ValueError("Cannot resume: inputs, Judge settings or CV model differ")
                data = scores.read_bytes() if scores.exists() else b""
                valid_end = 0
                lines = data.splitlines(keepends=True)
                for index, line in enumerate(lines):
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        if index == len(lines) - 1 and not line.endswith(b"\n"):
                            break
                        raise ValueError("Invalid scores.jsonl record; refusing to discard completed data")
                    self.records.append(record)
                    valid_end += len(line)
                keys = [(r.get("index"), r.get("turn"), r.get("dimension")) for r in self.records]
                if keys != self.expected[:len(keys)]:
                    raise ValueError("Saved scores must be a unique ordered prefix of this evaluation")
                for record in self.records:
                    result = record.get("result")
                    score = result.get("score") if isinstance(result, dict) else None
                    if record.get("error") or type(score) is not int or not 0 <= score <= 4:
                        raise ValueError("Saved scores contain a technically invalid cell")
                if valid_end != len(data):
                    with scores.open("r+b") as stream:
                        stream.truncate(valid_end)
                if valid_end and not data[:valid_end].endswith(b"\n"):
                    with scores.open("ab") as stream:
                        stream.write(b"\n")
            else:
                if self.resume:
                    raise ValueError("Cannot resume an empty evaluation directory")
                self.output.mkdir(parents=True, exist_ok=True)
                temporary = header.with_name(f".{header.name}.{os.getpid()}.tmp")
                temporary.write_text(json.dumps(self.description, ensure_ascii=False, indent=2) + "\n")
                os.replace(temporary, header)
            self.stream = scores.open("a", encoding="utf-8")
            return self
        except BaseException:
            self.lock.release()
            raise

    def append(self, record):
        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.records.append(record)

    def __exit__(self, *args):
        if self.stream is not None:
            self.stream.close()
        self.lock.release()
