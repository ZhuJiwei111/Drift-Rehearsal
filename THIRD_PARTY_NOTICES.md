# Third-party scoring code

drift_rehearsal/scoring/lme.py is adapted from MT-OPSD mtopsd/judge.py,
commit 89f1e42083baa0df3c30fda6a9aa1623301751f3:
https://github.com/liangbingzhao/MT-OPSD
Scoring prompts are retained. Client creation uses the explicit endpoint adapter;
response validation and image MIME handling are adapted. Its license is in
third_party/MT-OPSD-LICENSE.

MSE prompts and scoring are derived from VINCIE's MSE-Bench evaluation:
https://github.com/ByteDance-Seed/VINCIE

Base model: https://huggingface.co/Qwen/Qwen-Image-Edit-2511
DINOv2: https://huggingface.co/facebook/dinov2-base
LPIPS: https://github.com/richzhang/PerceptualSimilarity

Third-party licenses apply to their respective components. Code licenses do
not relicense third-party source images or generated image content.
