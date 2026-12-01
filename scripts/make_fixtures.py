"""Generate fixtures/calibration.jsonl: labelled reviews plus a scripted judge.

The labels are hand-written. The scripted distributions stand in for a model and are drawn
from a seeded generator that is right about 80% of the time and overconfident, so the
reliability curve has something to show. They are not a real model's output; run
`llm-decide calibrate --provider openai` against a real endpoint for that.

    uv run python scripts/make_fixtures.py > fixtures/calibration.jsonl
"""

from __future__ import annotations

import json
import random

POSITIVE = [
    "Works exactly as described and the battery lasts all week.",
    "Sturdy, quiet, and easy to clean. Would buy again.",
    "Setup took two minutes and it has not dropped a connection since.",
    "The fabric feels better than the photos suggest.",
    "Great value for the price, my kids use it every day.",
    "Arrived early and was well packed. The lamp itself is lovely.",
    "Support replaced a faulty cable within a day. Happy customer.",
    "Sharp knife, comfortable handle, holds its edge.",
    "Fits my bike perfectly and the lock mechanism feels solid.",
    "Better sound than headphones that cost twice as much.",
    "Simple, does one thing well, no app required.",
    "My third one of these; they keep getting better.",
    "Not cheap, but worth every cent after a year of daily use.",
    "The instructions were clear and assembly was painless.",
    "Light enough to carry all day, the zips are solid.",
    "Fast charger, stays cool, cable is long enough.",
    "Honestly surprised how good this coffee grinder is.",
    "Colour is accurate and it washes well.",
    "Small scratch on arrival but it works great, keeping it.",
    "Okay, the manual is useless, but the product is excellent.",
]
NEGATIVE = [
    "Stopped working after three days.",
    "The lid cracked the first time it went in the dishwasher.",
    "Far too loud, returned it.",
    "Arrived two weeks late and the box was crushed.",
    "Support never answered my emails.",
    "Smaller than the listing claims and feels flimsy.",
    "The app needs an account just to turn on a light. No thanks.",
    "Battery barely lasts an afternoon.",
    "Smells of chemicals even after a week airing out.",
    "Overpriced for what it is.",
    "The strap broke on the second hike.",
    "Instructions missing and two screws short.",
    "Looks nice but leaks every time.",
    "Not compatible with my phone despite what the page says.",
    "It works, I suppose, but I expected much more for the price.",
    "Great packaging, shame the product inside is so poor.",
    "Replacement was just as broken as the first one.",
    "Heats unevenly and burnt the first batch.",
    "The colour faded after one wash.",
    "Love the design, hate that it overheats constantly.",
]


def main() -> None:
    rng = random.Random(20261201)
    items = [(t, "yes") for t in POSITIVE] + [(t, "no") for t in NEGATIVE]
    rng.shuffle(items)
    for i, (text, label) in enumerate(items, start=1):
        correct = rng.random() < 0.8
        confidence = min(0.99, 0.6 + 0.4 * rng.random() ** 0.5)
        predicted = label if correct else ("no" if label == "yes" else "yes")
        other = "no" if predicted == "yes" else "yes"
        dist = {predicted: round(confidence, 4), other: round(1 - confidence, 4)}
        row = {
            "id": f"review-{i:02d}",
            "question_id": "positive",
            "subject": text,
            "label": label,
            "scripted": {"distribution": {"yes": dist["yes"], "no": dist["no"]}},
        }
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
