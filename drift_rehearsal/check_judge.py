"""Check a Judge endpoint using IF, Cons and Quality requests."""
import argparse
import json
from pathlib import Path
import tempfile
from PIL import Image, ImageDraw
from .transport import LLMClient, add_judge_options
from .evaluate import score_chain

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--judge-model", required=True)
    add_judge_options(parser)
    args = parser.parse_args(argv)
    client = LLMClient("openai", args.judge_model, api_url=args.api_url,
                       profile=args.judge_profile, config=args.judge_config)
    with tempfile.TemporaryDirectory(prefix="mter-judge-check-") as temp:
        source = Path(temp) / "source.png"
        image = Path(temp) / "current.png"
        picture = Image.new("RGB", (256, 256), "white")
        ImageDraw.Draw(picture).rectangle((64, 64, 192, 192), fill="red")
        picture.save(source)
        ImageDraw.Draw(picture).rectangle((64, 64, 192, 192), fill="blue")
        picture.save(image)
        entity = {"label": "square", "kind": "object", "origin_turn": 0,
                  "attributes": {"presence": {"status": "active", "expected_value": True, "effective_from_turn": 0}}}
        ledger = {"turns": [{"turn": turn, "entities": {"square_1": entity}} for turn in (0, 1)]}
        task = {"index": 0, "context": ["Change the red square to blue."]}
        cv = [{"evidence": {"changed_ratio": (129 * 129) / (256 * 256),
                            "dino_sim_prev": None, "dino_sim_source": None}}]
        dimensions = []
        for record in score_chain(task, source, [image], ledger, cv, client, "connectivity-check"):
            dimensions.append(record["dimension"])
    print(json.dumps({"ok": True, "validated_dimensions": dimensions, "judge": client.describe()}))

if __name__ == "__main__":
    main()
