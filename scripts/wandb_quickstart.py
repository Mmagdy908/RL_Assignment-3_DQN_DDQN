"""Weights & Biases Quickstart Demo (Assignment 3 — Summary Item #3).

Can be run from the CLI:
    uv run python scripts/wandb_quickstart.py
or imported and called directly inside the Jupyter Notebook:
    from scripts.wandb_quickstart import run_wandb_quickstart
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import wandb


def is_wandb_authenticated() -> bool:
    """Return True if a W&B API key is configured without prompting interactively."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return bool(wandb.login(prompt=False))
    except TypeError:
        # Fallback for older wandb versions
        try:
            return bool(wandb.api.api_key)
        except Exception:
            return False
    except Exception:
        return False


def run_wandb_quickstart(
    project: str = "cmps458-assignment3-quickstart",
    mode: str = "auto",
    epochs: int = 10,
    learning_rate: float = 0.02,
) -> dict[str, Any]:
    """Execute the official W&B Quickstart experiment tracking demo.

    Args:
        project: Target W&B project name.
        mode: "online", "offline", or "auto" ("online" if authenticated else "offline").
        epochs: Number of simulated training epochs to log.
        learning_rate: Simulated learning rate recorded in run config.

    Returns:
        Dictionary summarizing run mode, run id, url (if online), and final metrics.
    """
    resolved_mode = mode
    if mode == "auto":
        resolved_mode = "online" if is_wandb_authenticated() else "offline"

    run = wandb.init(
        project=project,
        name="wandb-quickstart-demo",
        mode=resolved_mode,
        config={
            "learning_rate": learning_rate,
            "architecture": "DQN-Quickstart-Demo",
            "dataset": "Gymnasium-Classic-Control",
            "epochs": epochs,
        },
        reinit=True,
    )

    rng = random.Random(42)
    offset = rng.random() / 5.0
    final_acc = 0.0
    final_loss = 0.0

    for epoch in range(2, epochs + 2):
        acc = 1.0 - (2.0 ** -epoch) - rng.random() / epoch - offset
        loss = (2.0 ** -epoch) + rng.random() / epoch + offset
        wandb.log({"epoch": epoch - 1, "acc": acc, "loss": loss})
        final_acc = acc
        final_loss = loss

    run_url = getattr(run, "url", None)
    run_id = run.id
    run.finish()

    return {
        "mode": resolved_mode,
        "authenticated": is_wandb_authenticated(),
        "run_id": run_id,
        "url": run_url,
        "final_acc": round(final_acc, 4),
        "final_loss": round(final_loss, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the W&B Quickstart verification demo.")
    parser.add_argument(
        "--project",
        type=str,
        default="cmps458-assignment3-quickstart",
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "online", "offline"],
        default="auto",
        help="W&B mode ('auto' uses online when logged in, offline otherwise).",
    )
    args = parser.parse_args()

    summary = run_wandb_quickstart(project=args.project, mode=args.mode)
    print(f"[W&B Quickstart] Completed in mode='{summary['mode']}' (run_id={summary['run_id']})")
    if summary["url"]:
        print(f"[W&B Quickstart] Dashboard URL: {summary['url']}")
    elif not summary["authenticated"]:
        print(
            "[W&B Quickstart] Note: No W&B API key detected yet. "
            "Run `uv run wandb login` to push runs live to your academic account."
        )


if __name__ == "__main__":
    main()
