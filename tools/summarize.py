"""Aggregate the released Direct evaluation counts with no external dependencies."""

from collections import defaultdict
from pathlib import Path
import csv


def load_results(path):
    grouped = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["meeting"])
            if key in seen:
                raise ValueError(f"Duplicate meeting {key}")
            seen.add(key)
            if int(r["cp_errors"]) != sum(
                int(r[k]) for k in ("deletions", "insertions", "substitutions")
            ):
                raise ValueError(f"Inconsistent edit counts {key}")
            grouped[r["dataset"]].append(r)
    return grouped


def summarize(rows):
    def total(k):
        return sum(float(row[k]) for row in rows)

    def pct(a, b):
        return 100 * total(a) / total(b)

    return dict(
        meetings=len(rows),
        complete=int(total("complete")),
        errors=int(total("cp_errors")),
        characters=int(total("reference_chars")),
        cpcer=pct("cp_errors", "reference_chars"),
        der=pct("der_seconds", "ref_seconds"),
        split=pct("split_s", "matched_s"),
        merge=pct("merge_s", "matched_s"),
        extra_labels=int(total("aliases")),
    )


if __name__ == "__main__":
    rows = load_results(Path(__file__).resolve().parents[1] / "results" / "meetings.csv")
    if set(rows) != {"AliMeeting", "AISHELL-4"} or any(len(v) != 20 for v in rows.values()):
        raise ValueError("Expected both complete test rosters")
    for name, group in rows.items():
        r = summarize(group)
        print(
            f"{name}  cpCER {r['cpcer']:.4f}% ({r['errors']}/{r['characters']})  "
            f"DER {r['der']:.4f}%  split {r['split']:.4f}%  merge {r['merge']:.4f}%  "
            f"extra labels {r['extra_labels']}  complete {r['complete']}/{r['meetings']}"
        )
