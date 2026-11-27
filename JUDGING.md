# MTER-Bench judging rules

This document describes the public judging protocol in the paper's main
evaluation section and Supplementary Sections C.2 and H. The executable
instructions are in drift_rehearsal/scoring/prompts.py; per-sample context is
assembled in rubric.py and quality.py.

## Shared rules

The primary Judge is Qwen3.8-27B. Gemini 3.8 Flash is the secondary Judge;
the endpoint and served model name are supplied explicitly at evaluation time.
Under the default qwen request profile, each dimension is evaluated separately
with temperature 0.3, top-p 0.95, top-k 20, thinking disabled and structured JSON
output. Reproducible Judge seeds depend on the rubric prompt and input-image
hashes. Other request profiles/configurations are separate evaluation conditions;
their actual transmitted settings are recorded with the output. Score scopes,
evidence requirements and aggregation remain the same. See JUDGES.md.

| Score | Meaning |
| --- | --- |
| 4 | No detectable defect |
| 3 | Minor defect |
| 2 | Clear defect |
| 1 | Severe defect |
| 0 | Failed or unusable |

The Judge inspects images, records concrete evidence, explains its reasoning
and assigns integer scores. Each dimension passes at 3 or above.
Auxiliary measurements provide reference evidence; they do not determine a
score automatically. Missing optional measurements are not evidence of failure.

## Responsibilities and inputs

| Dimension | Visual inputs | Question |
| --- | --- | --- |
| IF | Previous input and current output; optional paired crops | Was the current instruction carried out at the right target, with the correct operation, direction and sufficient degree? |
| Cons | Source and current output; optional paired crops | Do still-valid requirements persist without unauthorized changes or additions? |
| Quality | Current output and two overlapping current-image detail views | Is the image technically well rendered and aesthetically sound under its requested appearance? |

IF receives the current instruction. Cons receives the instruction history,
the applicable requirement ledger and reference CV measurements. Attributes
introduced or changed in the current turn belong to IF; other persistent
attributes belong to Cons. An inherited unauthorized change still counts.

Optional IF/Cons crops apply to local, human and text edits. The reference is
resized to the output canvas. RGB differences above 64 define a bounding
rectangle; no crop is supplied when it is empty or exceeds 50% of the canvas.
The rectangle is expanded by max(8, round(0.15 * longer_side)), clipped, and
used for both images. Crop display dimensions follow Supplementary H.

Text content, color and placement belong to IF or Cons according to the
requirement's turn. Quality assesses independent visible glyph damage.
Scale, distance or occlusion alone does not prove glyph damage. When damage
makes the current text edit entirely unrecognizable, IF's exception applies
and Quality does not count the same damage again on either axis.

## Quality

### Current-image views

Only three visual inputs are supplied: the current full image and its two
detail crops. For width W and height H, let m=floor(W/2) and
o=max(1,floor(W/10)). The left crop is [0,0,min(W,m+o),H]; the right crop is
[max(0,m-o),0,W,H]. These deterministic overlapping views cover the frame.

Quality evaluates how content is rendered, rather than whether it should
be present. It does not score edit completion, object identity differences,
unauthorized additions/removals or text content. The prompt includes the
current instruction and explicit representation-style context. A separate
chronological texture-effect history retains explicit film-grain requests,
grain updates/removals and subsequent medium changes. Later removals and medium
replacements take precedence when interpreting the effect. This context explains
intentional grain; it does not authorize representation simplification or waive
independent rendering defects. Source edges
are text measurements; no source image is supplied to Quality.

### Technical and aesthetic axes

Technical quality concerns rendering integrity: anatomy, material and texture
structure, sharpness, noise, seams, pasted-on elements, physical plausibility
and glyph damage. Aesthetics concerns composition, lighting and color harmony.

Each axis receives an integer 0-4. Quality is min(technical, aesthetic).
High aesthetics cannot compensate for technical damage.

Each axis needs at least one concrete evidence item with severity none,
minor or major. A minor item caps its axis at 3; a major item caps it at 2.
An axis can receive 4 only without defect evidence. Scores of 3 need defect
evidence, and scores of 2 or below need major evidence.

### Material observations and style authorization

Before general evidence, the Judge records one to four current-specific
material observations. It describes local surface organization and material
response, not resemblance to a source or another example. Uniformity, absent
pores, small scale, blur or subject matter alone do not establish a defect.
Likewise coherent styling, polished lighting or sharp microtexture alone
do not excuse a visible material defect.

Each observation contains region, visible_structure, assessment, severity,
basis and style_quote. The assessments are:

| Assessment | Severity | Meaning |
| --- | --- | --- |
| plausible | none | A current-image observation supports plausible rendering. |
| defect | minor or major | Visible material damage; also cite it in technical evidence. |
| authorized_simplification | none | An applicable explicit representation instruction supports the simplification. |
| uncertain | none | The local fact cannot be resolved confidently; this alone neither raises nor lowers the score. |

The most recent qualifying instruction that explicitly changes the image's
representation, including a whole-scene film-look request, supplies the allowed style quote. It must be quoted exactly.
Temperature, brightness, hue, lighting and weather alone do not authorize
representation changes. An empty allowed list does not require photography:
judge plausibility within the depicted medium without inventing artistic intent.
A style quote can support other assessments, but never waives a visible defect.

### Edge bands

Inherited source bands and geometrically necessary bands are legitimate when
their position and size fit the authorized edit. Unexplained bands or bands
remaining where an extension asked for scene content are technical defects.
Legitimate bands remain legitimate on later turns.

Judge bands by direction. Sideways extension does not require new top/bottom
bands; vertical extension does not require new left/right bands; all-direction
extension does not justify any new band. For other instructions, use the
general geometric history.

The detector finds near-black full-length rows and columns and may also
detect genuinely dark scene content. Every measured side above 0% needs a
judgment, including severity none for legitimate bands or dark content.
Every minor/major band judgment requires technical evidence of equal severity.

History matching uses side and width within two percentage points. Preserve
the prior severity unless the band visibly changes, and explain a change.
History is reference evidence, not a program-assigned verdict.

### Response fields

The Quality JSON object uses this exact field order:

1. material_checks
2. evidence
3. edge_band_judgments
4. rationale
5. technical
6. aesthetic

The evaluator checks material observations, evidence coverage, score bounds
and severity consistency, then derives score=min(technical,aesthetic).
The schema is built by quality.quality_schema; admissible style
quotes are selected by quality.representation_quotes.

IF uses evidence, target_correct, operation_correct, degree_sufficient,
rationale, score. Cons uses evidence, rationale, score and requires coverage
of the applicable ledger entities. A false IF check or a Cons violation caps
the corresponding score at 3; a Cons score at 2 or below requires a violation.

## Aggregation and technical errors

All twelve turns are evaluated, including turns after an earlier turn failed to pass.
Per-turn rates use all 100 chains. Pooled dimension pass rates cover all
1,200 outputs per method. Cumulative SR_k requires all three dimensions to
pass in every turn through k; later recovery does not erase an earlier failure.

Invalid IF/Cons responses are retried at most twice with the same sampling
parameters. Evaluation stops if no valid response is obtained. Invalid Quality responses stop evaluation directly. Transport errors stop by default; explicitly
configured retries cover only transient network/rate/server failures and retain
the same request. --resume reconstructs history from validated saved cells. Technical errors do not
become model failures or reduce the denominator. Color difference, LPIPS and DINO image
metrics are reported separately and do not alter Judge scores. Runtime
commands are in README.md.
