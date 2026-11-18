#!/bin/sh
set -eu

label=${1:?Supply a unique experiment label}
cache=$(mktemp)
trap 'rm -f "$cache"' EXIT
docker exec -i paperless-ai-db-1 sh -c 'psql -U "$POSTGRES_USER" -d phoenix -XAt -v ON_ERROR_STOP=1' \
    < ai/src/paperless_ai/eval/export-metadata-replay.sql > "$cache"
sha256sum "$cache"
docker build --target test -f ai/Dockerfile -t paperless-metadata-replay-test .
docker run --rm --userns=host --entrypoint python paperless-metadata-replay-test \
    -m pytest -q tests/test_evaluator.py tests/test_jev_evaluator.py --durations=10
docker run --rm --userns=host --user 0 --network paperless-ai_traefik \
    --entrypoint python \
    -v "$cache:/tmp/replay.json:ro" \
    -v "$PWD/secrets/openai_api_key.txt:/run/secrets/openai_api_key:ro" \
    -v "$PWD/secrets/openrouter_api_key.txt:/run/secrets/openrouter_api_key:ro" \
    -v "$PWD/secrets/typesafe_api_token.txt:/run/secrets/typesafe_api_key:ro" \
    -e OPENAI_API_KEY_FILE=/run/secrets/openai_api_key \
    -e OPENROUTER_API_KEY_FILE=/run/secrets/openrouter_api_key \
    -e TYPESAFE_API_KEY_FILE=/run/secrets/typesafe_api_key \
    -e OTEL_EXPORTER_OTLP_ENDPOINT=http://phoenix:6006/v1/traces \
    paperless-metadata-replay-test -m paperless_ai.eval.replay_metadata /tmp/replay.json "$label"
