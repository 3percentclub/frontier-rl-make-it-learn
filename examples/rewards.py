"""Reward functions for the "Make it learn" GRPO demo.

They follow TRL's GRPOTrainer reward-function contract: take the generated
`completions` (plus any dataset columns as keyword arguments) and return one
float per completion. Run this file directly to see them score a few examples
and to see how GRPO turns a group of scores into advantages.
"""

from __future__ import annotations

import re
from statistics import mean, pstdev

ANSWER_PATTERN = re.compile(r"<answer>\s*(-?[\d,]*\.?\d+)\s*</answer>", re.DOTALL)


def _completion_text(completion) -> str:
    """TRL passes plain strings or, for chat datasets, a list of messages."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def _extract_answer(completion) -> str | None:
    match = ANSWER_PATTERN.search(_completion_text(completion))
    return match.group(1).replace(",", "") if match else None


def format_reward(completions, **kwargs) -> list[float]:
    """+1 when the model puts a number inside <answer></answer> tags."""
    return [1.0 if _extract_answer(c) is not None else 0.0 for c in completions]


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """+2 when the tagged number matches the dataset's `answer` column."""
    rewards = []
    for completion, expected in zip(completions, answer):
        predicted = _extract_answer(completion)
        try:
            is_correct = predicted is not None and abs(
                float(predicted) - float(str(expected).replace(",", ""))
            ) < 1e-6
        except ValueError:
            is_correct = False
        rewards.append(2.0 if is_correct else 0.0)
    return rewards


def group_advantages(scores: list[float]) -> list[float]:
    """GRPO's core idea: compare each try to the average of its own group."""
    average = mean(scores)
    spread = pstdev(scores)
    if spread == 0:
        return [0.0 for _ in scores]
    return [(score - average) / spread for score in scores]


if __name__ == "__main__":
    tries = [
        "Each box has 12 eggs, so 3 boxes is 36. <answer>36</answer>",
        "I think it's about 30.",
        "<answer>35</answer>",
        "3 x 12 = 36 eggs. <answer>36</answer>",
    ]
    gold = ["36"] * len(tries)

    totals = [
        f + c
        for f, c in zip(format_reward(tries), correctness_reward(tries, answer=gold))
    ]
    for text, total, adv in zip(tries, totals, group_advantages(totals)):
        direction = "do more" if adv > 0 else "do less" if adv < 0 else "neutral"
        print(f"score {total:.0f}  advantage {adv:+.2f}  ({direction})  {text[:48]!r}")
