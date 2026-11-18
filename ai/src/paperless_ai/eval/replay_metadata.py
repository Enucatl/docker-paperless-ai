"""Replay the original Phoenix test dataset with fixed historical inputs."""

import asyncio
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from phoenix.client import AsyncClient
from shared_inference import InferenceClient, InferenceError
from typesafe_sdk import TypeSafeClient

from paperless_ai.agents.smart_graph_agent import _get_completion_text
from paperless_ai.core.config import AgentConfig
from paperless_ai.eval.jev_evaluator import JevMetadataEvaluator
from paperless_ai.eval.run_evals import (
    jev_correspondent,
    jev_date,
    jev_metadata,
    jev_summary,
    jev_title,
)
from paperless_common.telemetry import setup_telemetry

OPENAI = "https://api.openai.com/v1"
OPENROUTER = "https://openrouter.ai/api/v1"
JUDGE = "jev-1.14.0"
MODELS = (
    ("gpt-6-luna", "flex", "none"),
    ("gpt-6.1-terra", "flex", "none"),
    ("gpt-6.2-sol", "default", "low"),
    ("z-ai/glm-5.3-flash", None, "minimal"),
    ("anthropic/claude-haiku-5.5", None, "low"),
    ("minimax/minimax-m3.1-flash", None, "low"),
)


async def replay(cache: Path, label: str) -> None:
    """Run six Phoenix experiments using one frozen request per example."""
    inputs = {
        json.loads(key)["file_path"]: json.loads(value)
        for key, value in json.loads(cache.read_text()).items()
    }
    if len(inputs) != 40 or any(
        not item["messages"][1]["content"].strip() for item in inputs.values()
    ):
        raise ValueError("Expected 40 distinct, nonempty historical requests")
    config = AgentConfig.from_env(required_models=())
    phoenix = AsyncClient(base_url="http://phoenix:6006")
    dataset = await phoenix.datasets.get_dataset(dataset="paperless-eval-test")
    if {example["input"]["file_path"] for example in dataset.examples} != inputs.keys():
        raise ValueError("Cached requests differ from the Phoenix dataset")
    setup_telemetry(service_name="paperless-metadata-replay")
    judge_client = TypeSafeClient(
        api_key=config.typesafe_api_key, model=JUDGE, base_url=config.typesafe_endpoint
    )
    judge = JevMetadataEvaluator(judge_client, JUDGE)
    try:
        for model, tier, effort in MODELS:
            endpoint = OPENAI if tier else OPENROUTER
            client = InferenceClient(
                base_url=endpoint,
                api_key=os.environ["OPENAI_API_KEY" if tier else "OPENROUTER_API_KEY"],
                provider="openai" if tier else "openrouter",
                domain="metadata_extraction",
                timeout=600 if tier == "flex" else 120,
            )
            settings = (
                dict(
                    service_tier=tier,
                    reasoning_effort=effort,
                    max_completion_tokens=2048,
                )
                if tier
                else dict(
                    reasoning={"effort": effort},
                    max_tokens=2048,
                    provider={"require_parameters": True},
                )
            )

            async def task(example):
                """Extract and score one document, retaining provider accounting."""
                request = inputs[example.input["file_path"]]
                started = time.monotonic()
                result = None
                for attempt in range(3):
                    try:
                        result = await client.complete(
                            model=model,
                            messages=request["messages"],
                            response_format=request["response_format"],
                            **settings,
                        )
                        break
                    except InferenceError as exc:
                        if attempt == 2 or exc.status_code not in (
                            429,
                            500,
                            502,
                            503,
                            504,
                        ):
                            raise
                        await asyncio.sleep(2 ** (attempt + 1))
                assert result is not None
                output = {
                    "extraction_s": time.monotonic() - started,
                    "attempts": attempt + 1,
                    "model": result.raw.get("model"),
                    "tier": result.raw.get("service_tier"),
                    "provider": result.raw.get("provider"),
                    "usage": result.raw.get("usage"),
                    "valid": False,
                }
                if tier and output["tier"] != tier:
                    return {**output, "failure": "Unexpected service tier"}
                try:
                    metadata = json.loads(_get_completion_text(result))
                    required = request["response_format"]["json_schema"]["schema"][
                        "required"
                    ]
                    if not isinstance(metadata, dict) or set(metadata) != set(required):
                        raise ValueError("Unexpected metadata keys")
                    if any(
                        value is not None and not isinstance(value, str)
                        for value in metadata.values()
                    ):
                        raise ValueError("Expected nullable metadata strings")
                    if (
                        metadata["date"] is not None
                        and date.fromisoformat(metadata["date"]).isoformat()
                        != metadata["date"]
                    ):
                        raise ValueError("Expected an ISO calendar date")
                except ValueError as exc:
                    return {**output, "failure": type(exc).__name__}
                output.update(metadata, valid=True)
                try:
                    score = await judge.evaluate(
                        document_context=request["messages"][1]["content"],
                        title=metadata["title"],
                        date=metadata["date"],
                        correspondent=metadata["correspondent"],
                        summary=metadata["summary"],
                    )
                except Exception as exc:
                    return {**output, "failure": f"Judge: {type(exc).__name__}"}
                return {
                    **output,
                    "judge_input_tokens": score.input_tokens,
                    "judge_output_tokens": score.output_tokens,
                    "_jev": {
                        "date": score.date_score,
                        "correspondent": score.correspondent_score,
                        "title": score.title_score,
                        "summary": score.summary_score,
                        "metadata": score.aggregate_score,
                        "model": score.model,
                    },
                }

            try:
                await phoenix.experiments.run_experiment(
                    dataset=dataset,
                    task=task,
                    evaluators=[
                        jev_date,
                        jev_correspondent,
                        jev_title,
                        jev_summary,
                        jev_metadata,
                    ],
                    experiment_name=f"{label} {model}",
                    experiment_metadata={
                        "historical_experiment": 7,
                        "typesafe_model": JUDGE,
                        "metadata_model": model,
                        "metadata_endpoint": endpoint,
                        **settings,
                    },
                    concurrency=4,
                    timeout=2000,
                )
            finally:
                await client.close()
    finally:
        judge_client.close()


if __name__ == "__main__":
    asyncio.run(replay(Path(sys.argv[1]), sys.argv[2]))
