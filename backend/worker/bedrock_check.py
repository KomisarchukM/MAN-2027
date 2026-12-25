from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import boto3

from ai_evaluator import _region


def _model_status(client: Any, model_id: str) -> dict[str, Any]:
    details = client.get_foundation_model(modelIdentifier=model_id)["modelDetails"]
    lifecycle = details.get("modelLifecycle", {})
    return {
        "model_id": model_id,
        "status": str(lifecycle.get("status", "UNKNOWN")),
        "name": details.get("modelName"),
        "input_modalities": details.get("inputModalities", []),
        "inference_types": details.get("inferenceTypesSupported", []),
    }


def _profile_models(client: Any, profile_id: str) -> list[str]:
    profile = client.get_inference_profile(inferenceProfileIdentifier=profile_id)
    models = profile.get("models", [])
    model_ids: list[str] = []
    for entry in models:
        arn = str(entry.get("modelArn", ""))
        if "/" in arn:
            model_ids.append(arn.rsplit("/", 1)[-1])
    return model_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the configured Bedrock model is ACTIVE in the Region."
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("BEDROCK_TEXT_MODEL_ID", ""),
        help="defaults to BEDROCK_TEXT_MODEL_ID",
    )
    parser.add_argument("--region", default=None, help="defaults to AWS_REGION")
    args = parser.parse_args(argv)
    if not args.model_id:
        print("Set BEDROCK_TEXT_MODEL_ID or pass --model-id.", file=sys.stderr)
        return 2

    try:
        region = _region(args.region)
        client = boto3.client("bedrock", region_name=region)
    except Exception as exc:
        print(f"Bedrock client setup failed: {exc}", file=sys.stderr)
        return 2

    model_ids = [args.model_id]
    is_profile = args.model_id.startswith(("us.", "eu.", "apac.", "global."))
    if is_profile:
        try:
            profile = client.get_inference_profile(
                inferenceProfileIdentifier=args.model_id
            )
            profile_status = str(profile.get("status", "UNKNOWN"))
            print(
                json.dumps(
                    {
                        "inference_profile": args.model_id,
                        "status": profile_status,
                        "type": profile.get("type"),
                    },
                    indent=2,
                )
            )
            if profile_status.upper() != "ACTIVE":
                print(
                    f"Inference profile {args.model_id} is not ACTIVE.",
                    file=sys.stderr,
                )
                return 1
            model_ids = _profile_models(client, args.model_id)
        except Exception as exc:
            print(f"Could not resolve inference profile {args.model_id}: {exc}", file=sys.stderr)
            return 1
        if not model_ids:
            print(f"No underlying models found for {args.model_id}.", file=sys.stderr)
            return 1

    results = []
    failed = False
    for model_id in model_ids:
        try:
            result = _model_status(client, model_id)
        except Exception as exc:
            print(f"{model_id}: unable to read model status: {exc}", file=sys.stderr)
            failed = True
            continue
        results.append(result)
        print(json.dumps(result, indent=2))
        if result["status"].upper() != "ACTIVE":
            failed = True
        if not is_profile and "ON_DEMAND" not in result["inference_types"]:
            print(
                f"{model_id} cannot be invoked directly in {region}. "
                "Use the Region's Geo inference profile ID instead, for example "
                f"eu.{model_id} in EU Regions or us.{model_id} in US Regions.",
                file=sys.stderr,
            )
            failed = True

    if failed:
        print(
            "Model/profile is not ACTIVE or cannot be invoked with the configured "
            "ID in this Region. Check the Bedrock console and choose an ACTIVE "
            "in-Region or Geo inference ID.",
            file=sys.stderr,
        )
        return 1
    print(f"All configured models are ACTIVE in {region}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())