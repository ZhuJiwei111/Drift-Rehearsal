# Using other Judge VLMs

The scoring rules and requirement ledgers are shared across Judges. Request
capabilities are selected separately. All supported profiles use the
OpenAI-compatible Chat Completions wire format; a native Responses,
generateContent or Messages endpoint needs an external compatible gateway.

| Profile | Request behavior |
| --- | --- |
| qwen (default) | Retains the published request controls: temperature 0.3, top-p 0.95, top-k 20, seed and enable_thinking=false. |
| openai | Omits top_k, chat_template_kwargs and seed by default. |
| gemini | Uses the Gemini OpenAI compatibility endpoint and omits those same nonportable fields. It does not claim to disable Gemini thinking. |

The table's numerical controls describe MTER evaluation. The official MSE/LME
adapters retain their own sampling defaults; profile adaptation still applies,
and their summary records the selected Judge configuration.

Model capabilities vary within a provider. Run the probe for the exact served
model and configuration before evaluating a full split.

~~~bash
export JUDGE_API_KEY=...
python -m drift_rehearsal.check_judge \
  --api-url http://localhost:8000/v1 \
  --judge-model YOUR_VLM \
  --judge-profile openai
~~~

The probe sends three normal requests, plus any transport or response-format retries. It uses a
small generated diagnostic image pair to exercise IF, Cons and Quality through their
actual input builders and response validators (four images for IF/Cons and
three for Quality). It needs no DINO/base weights,
does not measure Judge accuracy and does not produce benchmark scores.

Use the same arguments with evaluate or official. For example:

~~~bash
python -m drift_rehearsal.evaluate \
  --generated MTERBenchmark/generated --split drift_rehearsal \
  --dino-model weights/dinov2-base \
  --api-url http://localhost:8000/v1 --judge-model YOUR_VLM \
  --judge-profile openai --indices 0 \
  --output outputs/alternative-judge
~~~

## JSON configuration

--judge-config reads nonsecret request settings. A CLI --judge-profile overrides
the file's profile. For a Gemini compatibility endpoint:

~~~json
{
  "profile": "gemini",
  "response_mode": "json_schema",
  "api_key_env": "GEMINI_API_KEY",
  "parameters": {
    "reasoning_effort": "low",
    "max_tokens": 8192
  },
  "max_retries": 2,
  "timeout": 600
}
~~~

~~~bash
export GEMINI_API_KEY=...
python -m drift_rehearsal.check_judge \
  --api-url https://generativelanguage.googleapis.com/v1beta/openai \
  --judge-model YOUR_GEMINI_MODEL \
  --judge-config examples/judge-gemini.json
~~~

Use a thinking configuration supported by the selected model. The profile does
not convert Qwen's thinking switch to a provider-independent guarantee.

parameters overrides request fields. A null value removes a field; for example:

~~~json
{
  "profile": "openai",
  "response_mode": "json_schema",
  "parameters": {
    "max_tokens": null,
    "max_completion_tokens": 8192,
    "temperature": null,
    "top_p": null
  }
}
~~~

omit_parameters can list additional fields to omit. Model, messages, credentials
and response_format use their dedicated settings. Authentication is read from
api_key_env (default JUDGE_API_KEY); put only the environment variable name in
the config file, never a token.

response_mode is one of:

- json_schema: send the dimension's JSON Schema to the endpoint.
- json_object: request JSON mode and include the response schema as text.
- prompt: include the response schema as text without a response_format field.

All modes retain the same local score and evidence checks. There is no automatic
fallback between modes or automatic weakening of the scoring contract. Less
constrained models may fail the probe or evaluation.

max_retries defaults to zero for transport failures. When explicitly enabled,
it retries timeouts, connection failures, HTTP 429 and HTTP 5xx with the same
payload and bounded backoff. HTTP 400/401 and malformed configuration are not
retried as a different protocol. IF/Cons format retries remain at most two;
Quality contract errors stop directly.

evaluation.json records the effective Judge profile/configuration. Each new
score record stores request settings separately from rubric defaults. The
per-cell seed identifies the rubric's derived seed; request settings show
whether a seed was actually transmitted. Changing the Judge or request controls
changes the evaluation condition.

## Continue an interrupted MTER evaluation

Repeat the original evaluate command with --resume and the same output directory:

~~~bash
python -m drift_rehearsal.evaluate \
  --generated MTERBenchmark/generated --split drift_rehearsal \
  --dino-model weights/dinov2-base \
  --api-url http://localhost:8000/v1 --judge-model YOUR_VLM \
  --judge-profile openai --indices 0 \
  --output outputs/alternative-judge --resume
~~~

The evaluator validates saved cells, reconstructs Cons violation onset and
Quality edge-band history, and requests only missing cells. It rejects changed
inputs, ledgers, Judge settings or DINO identity. An incomplete final JSON line
left by a crash can be removed; other corruption is reported. Concurrent writers
to the same output are rejected.

Keep the served model revision fixed when resuming. Changing a server's weights
behind an unchanged model name cannot be detected by the client. Outputs created
without evaluation.json cannot be resumed safely; use a fresh output directory.
Resume is provided for the MTER evaluate entry point; the auxiliary official
entry point writes its summary only after completing its evaluation.
