"""Synthetic support ticket dataset generation."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

CATEGORIES: tuple[str, ...] = (
    "billing",
    "technical_issue",
    "account_access",
    "feature_request",
    "other",
)

CATEGORY_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for my subscription this month",
        "Please explain why my invoice has an unexpected fee",
        "My refund has not arrived after canceling the plan",
        "The credit card payment failed but the amount was deducted",
        "I need a copy of the receipt for my latest payment",
    ],
    "technical_issue": [
        "The dashboard returns a server error when I upload a file",
        "The mobile app crashes every time I open the reports tab",
        "API requests are timing out from our integration",
        "The page loads slowly and then shows a blank screen",
        "I see a bug when exporting the report to CSV",
    ],
    "account_access": [
        "I cannot log into my account after resetting my password",
        "My two factor authentication code is not working",
        "Please unlock my user because I am locked out",
        "I need help changing the email address on my account",
        "The password reset link expired before I could use it",
    ],
    "feature_request": [
        "Please add dark mode to the admin dashboard",
        "Can you support exporting analytics as a PDF",
        "We need a bulk user import feature for our team",
        "It would help if the API supported custom webhooks",
        "Please add more filters to the ticket search page",
    ],
    "other": [
        "I have a general question about your service",
        "Please point me to the right documentation page",
        "I want to update the company name on our workspace",
        "Can someone from support contact me later today",
        "I am not sure which team should handle this request",
    ],
}

PREFIXES = [
    "",
    "Hello support, ",
    "Hi team, ",
    "Urgent: ",
    "Could you help? ",
]

SUFFIXES = [
    "",
    " Thanks.",
    " This is blocking my work.",
    " Please advise.",
    " I already tried the documentation.",
]


def generate_ticket_text(category: str, rng: random.Random) -> str:
    if category not in CATEGORY_TEMPLATES:
        raise ValueError(f"Unknown category: {category}")

    template = rng.choice(CATEGORY_TEMPLATES[category])
    prefix = rng.choice(PREFIXES)
    suffix = rng.choice(SUFFIXES)
    account_id = rng.randint(1000, 9999)
    return f"{prefix}{template}{suffix} Ref {account_id}."


def generate_synthetic_tickets(rows_per_class: int = 100, seed: int = 42) -> pd.DataFrame:
    if rows_per_class <= 0:
        raise ValueError("rows_per_class must be greater than zero")

    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for category in CATEGORIES:
        for _ in range(rows_per_class):
            rows.append(
                {
                    "text": generate_ticket_text(category, rng),
                    "category": category,
                }
            )

    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["text", "category"])


def save_dataset(df: pd.DataFrame, path: Path | str) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def load_or_generate_dataset(
    path: Path | str,
    rows_per_class: int = 100,
    seed: int = 42,
    force_generate: bool = False,
) -> pd.DataFrame:
    dataset_path = Path(path)
    if dataset_path.exists() and not force_generate:
        return pd.read_csv(dataset_path)

    df = generate_synthetic_tickets(rows_per_class=rows_per_class, seed=seed)
    save_dataset(df, dataset_path)
    return df

