# Phoenix metadata model comparison, 2026-11-18

**Recommendation: GLM 5.3 Flash.** It had the highest mean metadata score,
the lowest observed OpenRouter usage cost, and a 1.46-second extraction median.
MiniMax is the alternative when typical latency matters most. Luna Flex is the
least expensive at published rates and nearly matched GLM's scores, but 16 of
40 documents needed retries and its extraction p95 was 48 seconds. No candidate
was deployed and no production document was updated.

All six runs completed 40/40 documents, with 40 valid structured outputs,
40 Jev scores for every field, and zero terminal failures per model. Phoenix
dataset ID 2 is the original 40-document `paperless-eval-test`.

| Model | Phoenix experiment | Metadata | Date | Correspondent | Title | Summary | Extraction seconds mean / median / p95 | Gross USD |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `z-ai/glm-5.3-flash` | [16](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxNg%3D%3D) | 0.8806 | 0.8788 | 0.8215 | 0.9415 | 0.9163 | 1.66 / 1.46 / 3.51 | 0.00727 |
| `gpt-6-luna` | [13](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxMw%3D%3D) | 0.8794 | 0.8805 | 0.8220 | 0.9357 | 0.9167 | 23.57 / 16.88 / 48.19 | 0.00300 |
| `minimax/minimax-m3.1-flash` | [18](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxOA%3D%3D) | 0.8759 | 0.8705 | 0.8225 | 0.9347 | 0.8725 | 1.38 / 1.04 / 3.31 | 0.00955 |
| `gpt-6.1-terra` | [14](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxNA%3D%3D) | 0.8719 | 0.8830 | 0.8035 | 0.9293 | 0.8890 | 2.73 / 2.39 / 4.59 | 0.03592 |
| `gpt-6.2-sol` | [15](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxNQ%3D%3D) | 0.8706 | 0.8778 | 0.7987 | 0.9353 | 0.9030 | 2.49 / 2.42 / 3.12 | 0.15416 |
| `anthropic/claude-haiku-5.5` | [17](https://phoenix.atlas.home.arpa/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDoxNw%3D%3D) | 0.8706 | 0.8858 | 0.7895 | 0.9365 | 0.8945 | 1.90 / 1.76 / 2.81 | 0.01181 |

Metadata is the arithmetic mean of date, correspondent, and title. Jev scores
are continuous judgments. Summary is a separate score. The replay measures
extracted correspondent only. It performs no correspondent resolution.
Extraction latency includes retries and backoff. The Phoenix task durations
include judging and orchestration.

| Model | Paired delta vs GLM | Wins / losses / ties | 95% paired bootstrap interval | Phoenix task seconds mean / median / p95 |
|---|---:|---|---|---|
| GLM | 0 | — | — | 1.83 / 1.63 / 3.66 |
| Luna | -0.0012 | 20 / 17 / 3 | [-0.0113, 0.0089] | 23.75 / 17.06 / 48.34 |
| MiniMax | -0.0047 | 14 / 23 / 3 | [-0.0157, 0.0056] | 1.55 / 1.21 / 3.46 |
| Terra | -0.0087 | 14 / 25 / 1 | [-0.0284, 0.0133] | 2.90 / 2.58 / 4.74 |
| Sol | -0.0100 | 16 / 22 / 2 | [-0.0223, 0.0015] | 2.66 / 2.58 / 3.29 |
| Haiku | -0.0100 | 16 / 20 / 4 | [-0.0282, 0.0075] | 2.07 / 1.92 / 2.96 |

All deltas use the same 40 documents. Each interval resamples document-level
deltas 10,000 times and spans zero. The recommendation rests on the combination
of scores, latency, and cost. Historical results remain in the
[September report](phoenix-paperless-eval-test-report.md). That run recorded
the moving judge alias `jev-latest` without its resolved version. This run
pinned and observed `jev-1.14.0` and included a summary question in every
judge request. The historical and current scores are separate series.

## Correspondent disagreements

- Example 14 is a memo signed by Roger Mozingo and explicitly addressed to RJR
  Legislative Counsel. GLM, Luna, Terra, and Haiku selected Mozingo
  (0.94–0.97). Sol and MiniMax selected RJR (0.55 and 0.77), which loses the
  distinction between the named sender and the organizational addressee.
- Example 32 is a telex with both BATRDD G and HENRI NL terminal identifiers.
  GLM and Sol selected HENRI NL (0.85 and 0.80). Luna selected BATRDD G (0.72)
  and MiniMax expanded the BAT identity (0.57). Terra and Haiku returned null.
  The attention line and correction referring to “our telex” support a sender
  interpretation, but the repeated terminal IDs alone do not identify each
  party unambiguously.
- Example 34 is a Newport ad with production notes. Sol selected the agency
  named in those notes (0.64). The other five chose R.J. Reynolds, the
  advertiser (0.89–0.94). Example 11 shows a different ambiguity. The
  publisher appears in the masthead and the article credits Frank McDonald
  and his agency. Across outputs Jev scored either organization from 0.35
  to 0.65. These examples separate author, publisher, and production credit.

## Request settings and accounting

Direct requests went to `https://api.openai.com/v1` using
`secrets/openai_api_key.txt`. OpenRouter requests used
`https://openrouter.ai/api/v1` with parameter-aware routing and no provider
pin. The response model IDs matched the requested IDs. All requests used
Chat Completions with the historical strict JSON schema, a 2,048-token
completion cap, and temperature omitted.

| Model | Tier requested | Reasoning requested | Input | Cache reads | Cache writes | Output | Reasoning tokens reported | Judge input / output |
|---|---|---|---:|---:|---:|---:|---:|---|
| GLM | OpenRouter default | minimal | 36,328 | 0 | 0 | 4,864 | 523 | 70,486 / 2,840 |
| Luna | Flex | none | 46,321 | 11,748 | 15,073 | 4,084 | 0 | 70,423 / 2,840 |
| MiniMax | OpenRouter default | low | 42,286 | 5,760 | 0 | 6,645 | 1,833 | 71,284 / 2,840 |
| Terra | Flex | none | 46,321 | 0 | 26,821 | 3,762 | 0 | 70,056 / 2,840 |
| Sol | Standard | low | 46,321 | 0 | 26,821 | 4,811 | 0 | 70,694 / 2,840 |
| Haiku | OpenRouter default | low | 83,233 | 0 | 0 | 6,979 | 0 | 70,625 / 2,840 |

A zero in a token-detail column means no tokens were reported in that
category. OpenRouter providers varied across requests. A direct Sol Flex
probe returned HTTP 400 for `service_tier=flex` on Chat Completions, despite
Sol appearing in the public pricing table. All 80 successful Flex responses
reported Flex. Luna needed nine second attempts and seven third attempts,
for 23 retries. Other models completed on the first attempt. The normal
non-streaming completion client ran four tasks at a time per experiment,
with 600-second Flex and 120-second other request timeouts, up to three
attempts for transient HTTP statuses, and 2- and 4-second backoff. The
client-run Phoenix task timeout was 2,000 seconds. No batch worker or lease
was involved. [OpenAI pricing](https://developers.openai.com/api/docs/pricing)

Gross cost uses OpenRouter response `usage.cost` and estimates direct OpenAI
cost from successful-response token counts and published rates, including
cache rates and assuming 30-minute writes. The OpenAI input/read/write/output
rates per million were Luna 0.05/0.005/0.0625/0.25, Terra
0.50/0.025/0.625/2.50, and Sol 2.00/0.10/2.50/10.00. Unsuccessful retry
responses supplied no usage for the estimate. Credits applied and net
invoice charges were unavailable from these responses and remain unverified.
The extraction gross figures exclude shared OCR and judging. OCR incurred
zero fresh calls. Judging used 423,568 input tokens and 17,040 output tokens,
approximately $0.01779 gross at $0.042 per million input tokens with free
output. [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
[TypeSafe pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost)

## Reproduction

The replay uses the original dataset and the exact historical model-visible
OCR text, prompt, and schema from GLM experiment 7. The export SHA-256 was
`b6701c105fd1853dc1026f9184430d958dbb3fc235165c94ebcb9fcfcda27412`.
Production OCR and Paperless were outside the replay path.

- Base Git revision `fbe17ace5772ac0bb3006d2ef87ce453c8b468b4`.
- Locked shared-inference revision `8fe5f2e1ba8eb2dc65166d60d141b8fb28f77049`.
- Uncommitted replay source SHA-256 `8eeb7a8b2e713cb7b35ef913ae185949f0c9d8a8b5c469f646d8ad2de0dbfb5a`.
- Jev evaluator with usage capture SHA-256 `2ffd9edcbe243940e75355ce486c843e1b654348235f12513573559be3243444`.
- Test and replay image `sha256:b540cfef071d9b75b406fb6f7c06a171869dc138d831227631a7b38167196fe7`.
- Phoenix server 21.0.0. Its native authentication was disabled as authorized.
  The browser router retains Authelia.

From the repository root, supply a unique run label.

```sh
python3 /home/user/.agents/skills/wake-run/scripts/wake_run.py \
  --command 'sh ai/src/paperless_ai/eval/run-metadata-replay.sh metadata-replay-rerun'
```

The disposable Docker test run passed all 13 targeted tests in 1.80 seconds,
with one warning. The combined build, tests, and replay took 8 minutes 40 seconds.
