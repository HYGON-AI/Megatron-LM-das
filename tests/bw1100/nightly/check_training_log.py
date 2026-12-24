"""Offline check: TFLOPS_BASELINE=108.7 python3 check_training_log.py train.log"""

import argparse
import os
import re
from decimal import Decimal, DecimalException
from pathlib import Path


STEPS = range(5, 11)
TOLERANCE = Decimal("0.05")
ITERATION = re.compile(r"\biter(?:ation)?\s*[:=]?\s*(\d+)\b", re.I)
THROUGHPUT = re.compile(
    r"\bTFLOP(?:/s|s)(?:/GPU)?\)?\s*[:=]\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?=[\s|,]|$)",
    re.I,
)
# Megatron reports this counter even on healthy steps. Ignore zero counts
# and option names such as --check-for-nan-in-loss-and-grad.
ZERO_NAN_COUNT = re.compile(r"\bnan iterations\s*[:=]\s*0+\b", re.I)
NAN = re.compile(r"\bnan\b(?!-[a-z])", re.I)


def check_log(lines, baseline):
    samples = {}
    saw_iteration = False
    has_nan = False
    for line in lines:
        if NAN.search(ZERO_NAN_COUNT.sub("", line)):
            has_nan = True
        iteration = ITERATION.search(line)
        if not iteration:
            continue
        saw_iteration = True
        step = int(iteration[1])
        if step in STEPS:
            throughput = THROUGHPUT.search(line)
            if throughput:
                samples[step] = Decimal(throughput[1])

    accuracy_ok = saw_iteration and not has_nan
    if len(samples) != len(STEPS):
        return False, accuracy_ok

    try:
        reference = Decimal(baseline)
        mean = sum(samples.values()) / len(STEPS)
        performance_ok = (
            reference.is_finite()
            and reference > 0
            and abs(mean - reference) <= reference * TOLERANCE
        )
    except DecimalException:
        performance_ok = False
    return performance_ok, accuracy_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8", errors="replace") as log:
            performance, accuracy = check_log(log, os.environ.get("TFLOPS_BASELINE", ""))
    except OSError:
        performance = accuracy = False
    result = (
        f"Performance: {'PASS' if performance else 'FAIL'}\n"
        f"Accuracy: {'PASS' if accuracy else 'FAIL'}"
    )
    print(result)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as output:
            print(f"```text\n{result}\n```", file=output)
    return 0 if performance and accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())
