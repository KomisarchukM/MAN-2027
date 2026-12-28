#!/usr/bin/env python3
"""Create the project's monthly cost budget if it does not already exist."""

from __future__ import annotations

import os
import sys

import boto3
from botocore.exceptions import ClientError

BUDGET_NAME = "visual-prompt-scanner-monthly"


def main() -> int:
    email = os.environ.get("ALERT_EMAIL", "").strip()
    if not email:
        print("Set ALERT_EMAIL to the address for budget notifications.", file=sys.stderr)
        return 2
    limit = os.environ.get("MONTHLY_BUDGET_USD", "20").strip()
    try:
        float(limit)
    except ValueError:
        print("MONTHLY_BUDGET_USD must be numeric.", file=sys.stderr)
        return 2

    account_id = boto3.client("sts").get_caller_identity()["Account"]
    budgets = boto3.client("budgets", region_name="us-east-1")
    try:
        budgets.describe_budget(AccountId=account_id, BudgetName=BUDGET_NAME)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code != "NotFoundException":
            raise
    else:
        print(f"Budget {BUDGET_NAME!r} already exists; leaving it unchanged.")
        return 0

    budget = {
        "BudgetName": BUDGET_NAME,
        "BudgetLimit": {"Amount": limit, "Unit": "USD"},
        "TimeUnit": "MONTHLY",
        "BudgetType": "COST",
    }
    subscriber = [{"SubscriptionType": "EMAIL", "Address": email}]
    notifications = [
        {
            "Notification": {
                "NotificationType": "ACTUAL",
                "ComparisonOperator": "GREATER_THAN",
                "Threshold": 80,
                "ThresholdType": "PERCENTAGE",
            },
            "Subscribers": subscriber,
        },
        {
            "Notification": {
                "NotificationType": "FORECASTED",
                "ComparisonOperator": "GREATER_THAN",
                "Threshold": 100,
                "ThresholdType": "PERCENTAGE",
            },
            "Subscribers": subscriber,
        },
    ]
    budgets.create_budget(
        AccountId=account_id,
        Budget=budget,
        NotificationsWithSubscribers=notifications,
    )
    print(f"Created {BUDGET_NAME!r} with notifications to {email}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())