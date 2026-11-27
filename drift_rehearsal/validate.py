"""Validate benchmark images and requirements without loading models or calling APIs."""
import argparse,io,json
from pathlib import Path
from PIL import Image
from .data import PACKAGE_ROOT,load_tasks,load_color_reference_plan
from .results import RESULT_SPLITS,IMAGE_COLUMNS,result_rows
from .evaluate import load_ledger
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",default=PACKAGE_ROOT/"MTERBenchmark",type=Path)
    p.add_argument("--tasks-file",type=Path,help="Task file relative to --benchmark")
    p.add_argument("--generated",action="store_true",help="Also check packaged generation sets")
    a=p.parse_args(argv);tasks=load_tasks(a.benchmark,tasks_file=a.tasks_file)
    load_color_reference_plan(a.benchmark,tasks)
    for task in tasks:
        load_ledger(a.benchmark,task)
        with Image.open(a.benchmark/task["image"]) as im:im.verify()
    result={"chains":len(tasks),"turns":sorted({len(t["context"]) for t in tasks}),"images_and_requirements":"OK","color_reference_plan":"OK"}
    if a.generated:
        result["generated"]=validate_generated(a.benchmark,tasks)
    print(json.dumps(result))
def validate_generated(benchmark, canonical_tasks):
    root = Path(benchmark) / "generated"
    files = list((root / "data").iterdir())
    if not files or any(file.suffix != ".parquet" for file in files):
        raise ValueError("Expected only Parquet files in result data/")
    actual = {file.stem.rsplit("-", 3)[0] for file in files}
    if actual != set(RESULT_SPLITS):
        raise ValueError("Expected all seven method splits")
    expected = {task["index"] for task in canonical_tasks}
    chains = images = 0
    for split in RESULT_SPLITS:
        seen = set()
        for row in result_rows(root, split):
            seen.add(row["id"])
            for name in IMAGE_COLUMNS:
                with Image.open(io.BytesIO(row[name]["bytes"])) as image:
                    if image.format != "PNG":
                        raise ValueError("Expected embedded PNG result images")
                    image.verify()
                images += 1
        if seen != expected:
            raise ValueError("Generated task membership differs: " + split)
        chains += len(seen)
    return {"methods": len(RESULT_SPLITS), "chains": chains, "images": images}

if __name__=="__main__":main()
