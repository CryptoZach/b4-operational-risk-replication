#!/usr/bin/env python3
"""Propose exact PAPER.md substitutions from a pair of derived-number JSONs.

Companion to derive_paper_numbers.py. That script says WHAT each number is under a given result
set; this one says WHERE each appears in the manuscript and what it would become. Every proposal is
printed with its line number, the full line, and the exact old-to-new token, so a human (or a
reviewing session) adjudicates each one rather than trusting a blind search and replace.

Deliberately does NOT write. A blind rewrite is how a correction cycle introduces its own defects,
and several of the numbers below appear in contexts where the surrounding prose has to change too
(a "rises from X to Y" clause can reverse direction, and the rounding a sentence uses is often
load-bearing, as with the four-decimal coefficients of variation that exist so a ratio reproduces).

Usage:
    python3 propose_paper_substitutions.py --old derived_archived.json --new derived_v7.json \
        [--paper ../../PAPER.md] [--min-pct 0.0]
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_PAPER = Path(__file__).resolve().parent.parent.parent / "PAPER.md"


def printed_forms(v):
    """The shapes a value plausibly takes in prose. Kept tight: a loose form set produces false
    matches on unrelated numbers, which is worse than missing one, because a missed number shows up
    in the reconciliation pass while a false match can be applied by mistake."""
    f = float(v)
    out = set()
    if abs(f) >= 1000:
        out.add(f"{f:,.0f}")
        out.add(f"{f:.0f}")
    elif f == int(f) and abs(f) >= 10:
        out.add(f"{f:.0f}")
    else:
        base = "%g" % f
        out.add(base)
        for d in (2, 3, 4):
            cand = f"{f:.{d}f}"
            if float(cand) == round(f, d):
                out.add(cand)
        out = {s for s in out if "." in s and len(s.split(".")[-1]) >= 2}
    return sorted(out, key=len, reverse=True)


def matching_new_form(old_form, new_value):
    """Render the new value at the SAME precision and thousands style the manuscript used, so a
    sentence that quotes four decimals keeps four and one that quotes a comma keeps the comma."""
    f = float(new_value)
    if "," in old_form:
        return f"{f:,.0f}"
    if "." in old_form:
        return f"{f:.{len(old_form.split('.')[-1])}f}"
    return f"{f:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--paper", type=Path, default=DEFAULT_PAPER)
    ap.add_argument("--min-pct", type=float, default=0.0,
                    help="only propose where the value moved by at least this percent")
    args = ap.parse_args()

    old = json.loads(args.old.read_text())
    new = json.loads(args.new.read_text())
    lines = args.paper.read_text().split("\n")

    unchanged, proposals, absent = [], [], []

    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if a is None or b is None:
            continue
        if isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
            continue
        if float(a) == float(b):
            unchanged.append(key)
            continue
        pct = 100 * (float(b) - float(a)) / float(a) if a else float("inf")
        if abs(pct) < args.min_pct:
            continue

        hits = []
        for i, line in enumerate(lines, 1):
            for form in printed_forms(a):
                if re.search(r"(?<![\d.,])" + re.escape(form) + r"(?![\d])", line):
                    hits.append((i, line, form, matching_new_form(form, b)))
                    break
        if hits:
            proposals.append((key, a, b, pct, hits))
        else:
            absent.append((key, a, b, pct))

    print(f"PAPER.md substitution proposals: {args.old.name} -> {args.new.name}")
    print("=" * 90)
    for key, a, b, pct, hits in proposals:
        print(f"\n## {key}:  {a} -> {b}   ({pct:+.2f}%)   {len(hits)} site(s)")
        for i, line, oldf, newf in hits:
            print(f"   L{i}: '{oldf}' -> '{newf}'")
            snippet = line.strip()
            print(f"        {snippet[:200]}{'...' if len(snippet) > 200 else ''}")

    print("\n" + "=" * 90)
    print(f"{len(proposals)} moved value(s) located in the manuscript")
    if absent:
        print(f"\n{len(absent)} moved value(s) NOT found verbatim (rounded differently, or the")
        print("manuscript states them only in prose; check each by hand):")
        for key, a, b, pct in absent:
            print(f"   {key:38s} {a} -> {b}  ({pct:+.2f}%)")
    if unchanged:
        print(f"\n{len(unchanged)} value(s) did not move: {', '.join(unchanged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
