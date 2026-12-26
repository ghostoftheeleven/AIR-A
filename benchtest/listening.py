"""Two-interval listening test. No sound generation, playback or fan control."""

import csv
import json
import secrets
from math import comb, fsum
from pathlib import Path


def binomial(k, n, p):
    if not isinstance(n, int) or not 1 <= n <= 400 or not 0 <= p <= 1:
        raise ValueError("Check number of trials and probability")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return fsum(comb(n, j) * p**j * (1.0 - p) ** (n - j) for j in range(k + 1))


def upper(k, n, alpha=0.05):
    """Exact one-sided Clopper-Pearson upper bound by inverting the binomial CDF."""
    if not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError("Invalid counts or alpha")
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = 0.5 * (lo + hi)
        if binomial(k, n, p) > alpha:
            lo = p
        else:
            hi = p
    return hi


def evaluate(k, n, threshold=2 / 3, alpha=0.05):
    if not 0 <= k <= n or not 0.5 < threshold < 1:
        raise ValueError("Invalid counts or threshold")
    up = upper(k, n, alpha)
    low = 1 - upper(n - k, n, alpha)
    above = binomial(n - k, n, 0.5)
    below = binomial(k, n, 0.5)
    if below <= alpha:
        flag = "check_reversal"
    elif above <= alpha:
        flag = "detectable"
    elif up < threshold:
        flag = "below_chosen_threshold"
    else:
        flag = "unresolved"
    return {
        "correct": k,
        "trials": n,
        "fraction": k / n,
        "lower_one_sided": low,
        "upper_one_sided": up,
        "threshold": threshold,
        "alpha": alpha,
        "p_above_chance": above,
        "p_below_chance": below,
        "flag": flag,
    }


def design(n):
    rows = [evaluate(k, n) for k in range(n + 1)]
    below = [r["correct"] for r in rows if r["flag"] == "below_chosen_threshold"]
    detected = min(
        (r["correct"] for r in rows if r["flag"] == "detectable"), default=n + 1
    )

    def rate(p):
        return (
            0.0
            if not below
            else binomial(max(below), n, p) - binomial(min(below) - 1, n, p)
        )

    return {
        "trials": n,
        "range_to_support_limit": ([min(below), max(below)] if below else []),
        "detectable_from": (detected if detected <= n else None),
        "support_if_guessing": rate(0.5),
        "support_if_60pct": rate(0.6),
        "support_if_limit": rate(2 / 3),
        "detectable_if_75pct": binomial(n - detected, n, 0.25),
    }


def create(folder, n=40):
    """One predeclared test for one listener and condition, with concealed key."""
    if not 20 <= n <= 400:
        raise ValueError("Select 20–400 trials in advance")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "operator").mkdir()
    (folder / "listener").mkdir()
    test = secrets.token_hex(5)
    for blind, where in [
        (True, folder / "listener" / "answers.csv"),
        (False, folder / "operator" / "order.csv"),
    ]:
        with where.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["test", "trial", "answer" if blind else "on_interval"])
            for i in range(1, n + 1):
                writer.writerow([test, i, "" if blind else secrets.choice([1, 2])])
    (folder / "plan.json").write_text(
        json.dumps({"test": test, "n": n, "threshold": 2 / 3, "alpha": 0.05}, indent=2)
        + "\n"
    )
    return test


def responses(path, plan, col):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["test", "trial", col]:
            raise ValueError("Invalid header " + str(path))
        entries = list(reader)
    if len(entries) != plan["n"]:
        raise ValueError("Wrong number of trials")
    values = []
    for i, row in enumerate(entries, 1):
        if row.get("test") != plan["test"] or row.get("trial") != str(i) or None in row:
            raise ValueError(f"{path}: wrong test, number or order at trial {i}")
        if row.get(col) not in ("1", "2"):
            raise ValueError(f"{path}: missing choice in trial {i}")
        values.append(int(row[col]))
    return values


def score(folder):
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    key = responses(folder / "operator" / "order.csv", plan, "on_interval")
    answers = responses(folder / "listener" / "answers.csv", plan, "answer")
    out = evaluate(
        sum(a == b for a, b in zip(key, answers)),
        plan["n"],
        plan["threshold"],
        plan["alpha"],
    )
    out["test"] = plan["test"]
    out["answer_1"] = answers.count(1)
    out["on_interval_1"] = key.count(1)
    for j in (1, 2):
        out[f"correct_when_{j}"] = sum(a == b == j for a, b in zip(key, answers))

    # A preference for one button could mask poor sensitivity. A very
    # unbalanced sequence of stimuli also warrants inspecting the test.
    def bias(seq):
        return min(1.0, 2 * binomial(min(seq.count(1), seq.count(2)), len(seq), 0.5))

    out["answer_bias_p"] = bias(answers)
    out["order_bias_p"] = bias(key)
    out["review_bias"] = bool(
        min(out["answer_bias_p"], out["order_bias_p"]) <= plan["alpha"]
    )
    if out["review_bias"] and out["flag"] == "below_chosen_threshold":
        out["flag"] = "check_interval_bias"
    return out
