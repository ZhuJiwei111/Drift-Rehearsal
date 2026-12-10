# Drift Rehearsal and MTER-Bench

Inference and evaluation for Drift Rehearsal and MTER-Bench (100 images,
12 editing turns each).

This repository contains inference, evaluation and image-metric code only.
Training code for the two stages described in the paper is not part of this
release.

| Repository | Contents |
| --- | --- |
| [Code](https://github.com/ZhuJiwei111/Drift-Rehearsal) | Generation, evaluation and image metrics |
| [Model](https://huggingface.co/drift-rehearsal/Drift-Rehearsal) | Student LoRA |
| [Benchmark](https://huggingface.co/datasets/drift-rehearsal/MTER-Bench) | Sources, instructions, requirements and protocol |
| [Results](https://huggingface.co/datasets/drift-rehearsal/MTER-Bench-results) | Image-only results for seven methods |

## Setup

Use Python 3.11 and run commands from the code repository:

~~~bash
git clone https://github.com/ZhuJiwei111/Drift-Rehearsal.git
cd Drift-Rehearsal
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Generation requires CUDA with BF16 support. The transformer, VAE and LoRA stay
on GPU; the text encoder moves to GPU for prompt encoding, then returns to CPU.
Peak memory has not been benchmarked. Evaluation uses CPU CV computation by
default and a separately served Judge VLM.

## Download

The model, benchmark and result repositories are downloaded with the commands
below. If a download reports an access error, run `hf auth login` and retry.

~~~bash
# Student LoRA: generation
hf download drift-rehearsal/Drift-Rehearsal --local-dir models
# Benchmark: generation or evaluation
hf download drift-rehearsal/MTER-Bench --repo-type dataset --local-dir MTERBenchmark
# Optional: one method's results
hf download drift-rehearsal/MTER-Bench-results --repo-type dataset \
  --include "data/nano_banana_2-*.parquet" --include "*.md" \
  --include LICENSE --include NOTICE --include .gitattributes \
  --local-dir MTERBenchmark/generated
~~~

Change nano_banana_2 to another [method split](https://huggingface.co/datasets/drift-rehearsal/MTER-Bench-results).
Remove all --include options to download every method.

Download the external weights needed by your entry point:

~~~bash
# Generation
hf download Qwen/Qwen-Image-Edit-2511 --local-dir weights/qwen-image-edit-2511
# Evaluation and image metrics
hf download facebook/dinov2-base config.json model.safetensors --local-dir weights/dinov2-base
# Image metrics only
mkdir -p weights
curl --fail --location https://download.pytorch.org/models/alexnet-owt-7be5be79.pth -o weights/alexnet-owt-7be5be79.pth
~~~

## Generate

Single image:

~~~bash
python -m drift_rehearsal.inference \
  --base-model weights/qwen-image-edit-2511 \
  --image input.jpg --prompt "Change the jacket to blue." \
  --output outputs/edit.png
~~~

Benchmark trajectories:

~~~bash
python -m drift_rehearsal.inference \
  --base-model weights/qwen-image-edit-2511 --output outputs/mter
~~~

The downloaded student LoRA is the default; --lora selects another file.
Generation uses 40 steps, CFG 4 with norm rescaling and approximately 1 MP.
Use --indices 0 for one trajectory and a fresh output directory.
Batch outputs are <output>/<index>/turn<turn>.png.

Python:

~~~python
from drift_rehearsal.inference import Editor

editor = Editor("weights/qwen-image-edit-2511")
editor.edit("input.jpg", "Change the jacket to blue.", seed=0).save("edit.png")
~~~

## Evaluate

Use the same Judge model and profile for preflight and evaluation.
Set JUDGE_API_KEY if the endpoint requires authentication.

~~~bash
python -m drift_rehearsal.check_judge \
  --api-url http://localhost:8000/v1 --judge-model Qwen3.8-27B \
  --judge-profile qwen

python -m drift_rehearsal.evaluate \
  --generated MTERBenchmark/generated --split nano_banana_2 \
  --dino-model weights/dinov2-base \
  --api-url http://localhost:8000/v1 --judge-model Qwen3.8-27B \
  --judge-profile qwen --output outputs/nano-banana-2-eval
~~~

For your generated trajectories, use --generated outputs/mter and omit --split.
Use --indices to match the generated subset. Add --resume to the same evaluation
command after an interruption. Outputs include scores.jsonl, summary.json,
evaluation.json and reusable CV evidence under cv/.

IF, Cons and Quality each pass at >= 3. Cumulative success requires every
dimension to pass at every turn through the reported turn.
See [judging rules](JUDGING.md) and [other Judge VLMs](JUDGES.md).

## Image metrics

~~~bash
python -m drift_rehearsal.metrics \
  --generated MTERBenchmark/generated --split nano_banana_2 \
  --dino-model weights/dinov2-base \
  --alexnet weights/alexnet-owt-7be5be79.pth \
  --cv-root outputs/nano-banana-2-eval/cv \
  --output outputs/nano-banana-2-metrics.jsonl
~~~

This reports anchored CIEDE2000, source LPIPS and source DINO similarity.
CIEDE2000 requires the benchmark's delta_reference.json.

## Data validation and other benchmarks

~~~bash
python -m drift_rehearsal.validate
~~~

Add --generated to validate only after downloading all seven result methods.
MSE/LME scoring is available via
python -m drift_rehearsal.official --help; tasks.jsonl uses index, image and
context fields with 5 instructions for MSE or 10 for LME.

For Python result loading and streaming, see the
[result dataset card](https://huggingface.co/datasets/drift-rehearsal/MTER-Bench-results).

## License

Code, LoRA and project-authored annotations: [Apache-2.0](LICENSE).
Image terms: [DATA_LICENSE.md](DATA_LICENSE.md).
Attributions: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
