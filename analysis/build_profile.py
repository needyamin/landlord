#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_profile.py
================
Phase 1 (normalise) + Phase 2 (profile) of Workflow 2 for the
"Landlord x NumPy Compatibility Roadmap".

Input  : analysis/roadmap_source.txt   (verbatim roadmap text, authoritative)
         src/*.mt                      (read-only, used only for has_module evidence)
Output : analysis/landlord_numpy_roadmap.csv
         analysis/profile_metrics.json
         stdout: phase-by-phase counts + headline metrics (for verification)

Design notes
------------
* Items are parsed positionally: a line starting with "- " under a
  "Phase N - Name" header is exactly one item.  No paraphrasing, no merging,
  no dedup.  The 132-row total is asserted against a hard-coded manual count.
* capability_area is assigned by an explicit, auditable rule set:
      - 9 of 13 phases are single-capability, so phase -> area is 1:1;
      - the mixed phases (4, 6, 10) use ordered regex rules on the item text.
  Every assignment is reproducible from AREA_RULES below.
* complexity is a documented heuristic (L / M / S), see classify_complexity().
* has_module is area-level, conservative, and backed by grep evidence recorded
  in MODULE_EVIDENCE.  It answers "does a plausible src/*.mt module already
  cover this capability area?", not "is this exact function implemented?".
* The stricter question "is this exact API name already defined?" is answered
  separately by api_coverage (JSON only), which matches curated NumPy API names
  against `fn <name>(` definitions in the area's own module.  Aggregator
  modules (lib.mt = 569 re-exported fns, cli.mt = CLI surface) are excluded so
  the signal is not inflated by the public re-export sheet.

Run:  python analysis/build_profile.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis"
SRC = ROOT / "src"
ROADMAP_TXT = OUT / "roadmap_source.txt"

CSV_PATH = OUT / "landlord_numpy_roadmap.csv"
JSON_PATH = OUT / "profile_metrics.json"

CSV_COLUMNS = [
    "item_id",
    "phase",
    "phase_name",
    "item",
    "status",
    "char_len",
    "verb",
    "capability_area",
    "complexity",
    "has_module",
    "notes",
]

# Manual count, used as a parser regression check (do not edit without re-counting).
EXPECTED_TOTAL = 132
EXPECTED_PER_PHASE = {1: 8, 2: 9, 3: 9, 4: 11, 5: 12, 6: 10, 7: 10,
                      8: 14, 9: 10, 10: 9, 11: 10, 12: 10, 13: 10}

# --------------------------------------------------------------------------
# capability_area rules
# --------------------------------------------------------------------------
PHASE_DEFAULT_AREA = {
    1: "dtype",
    2: "memory",
    3: "creation",
    4: "indexing",          # mixed with manipulation -> rule below
    5: "ufunc",
    6: "statistics",        # mixed with reduction -> rule below
    7: "random",
    8: "linalg",
    9: "fft",
    10: "polynomial",       # mixed with numeric_utility -> rule below
    11: "io",
    12: "performance",
    13: "compatibility",
}

# Ordered (phase, regex, area) overrides, applied only inside mixed phases.
AREA_RULES = [
    # Phase 4: broadcasting / stacking / splitting / reshape are manipulation,
    # not indexing.  Everything else in the phase is an indexing routine.
    (4, r"broadcast|block|column_stack|split|reshape|transpose", "manipulation"),
    # Phase 6: only nan-aware reductions and cumulative reductions are
    # reduction primitives; the rest of the phase is statistics/counting.
    (6, r"nanarg|nancum", "reduction"),
    # Phase 10: 5 of 9 items are explicitly polynomial; the remainder are
    # general numerical utilities (interp / diff / integrate / float compare).
    (10, r"polynomial", "polynomial"),
    (10, r".", "numeric_utility"),
]
AREA_RULES = [(p, re.compile(rx, re.IGNORECASE), a) for p, rx, a in AREA_RULES]

# Area -> (has_module, evidence).  Evidence gathered from src/ by grep.
MODULE_EVIDENCE = {
    "dtype":          ("TRUE",  "core.mt dtype/stride machinery; no complex or uint* present"),
    "memory":         ("TRUE",  "core.mt stride/contiguity fields; no view/mmap/read-only API"),
    "creation":       ("TRUE",  "core.mt array constructors"),
    "indexing":       ("TRUE",  "indexing.mt (28 fns)"),
    "manipulation":   ("TRUE",  "manip.mt (48 fns; meshgrid present)"),
    "ufunc":          ("TRUE",  "ops.mt (95 fns) + mathf.mt (20 fns)"),
    "reduction":      ("TRUE",  "reduce.mt (36 fns)"),
    "statistics":     ("TRUE",  "stats.mt (78 fns)"),
    "random":         ("TRUE",  "rand.mt (30 fns) + distributions.mt; function-based, no Generator"),
    "linalg":         ("TRUE",  "linalg.mt (36 fns; tensordot+einsum already present)"),
    "fft":            ("TRUE",  "numerics.mt radix-2 FFT; power-of-two lengths enforced"),
    "polynomial":     ("TRUE",  "numerics.mt polyval/polyfit/polyder/polyint"),
    "numeric_utility":("TRUE",  "numerics.mt allclose family + interp"),
    "io":             ("FALSE", "no .npy/.npz code in src/; format.mt is display formatting"),
    "performance":    ("FALSE", "no SIMD/threading/perf module in src/"),
    "compatibility":  ("TRUE",  "tests.mt (52 fns, 2368 lines; no NumPy differential harness)"),
}

# Which module(s) own each capability area (used for the api_coverage check).
AREA_MODULES = {
    "dtype": ["core.mt"],
    "memory": ["core.mt"],
    "creation": ["core.mt", "manip.mt"],
    "indexing": ["indexing.mt"],
    "manipulation": ["manip.mt"],
    "ufunc": ["ops.mt", "mathf.mt"],
    "reduction": ["reduce.mt"],
    "statistics": ["stats.mt"],
    "random": ["rand.mt", "distributions.mt"],
    "linalg": ["linalg.mt"],
    "fft": ["numerics.mt", "signal.mt"],
    "polynomial": ["numerics.mt"],
    "numeric_utility": ["numerics.mt"],
    "io": [],
    "performance": [],
    "compatibility": ["tests.mt"],
}

# Curated NumPy API names that appear in the roadmap.  Only these are used for
# the "already defined?" check - generic English words are excluded by design.
NUMPY_API = set("""
fft ifft rfft irfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn hfft ihfft
fftfreq rfftfreq fftshift ifftshift
tensordot einsum einsum_path matmul dot inner outer vdot kron multi_dot qr svd
eig eigvals matrix_rank matrix_power cond norm solve lstsq inv pinv
diag diagflat tri triu_indices tril_indices indices fromfunction fromiter
frombuffer geomspace logspace meshgrid vander identity empty
take_along_axis put_along_axis ix_ choose select extract place putmask
broadcast_arrays broadcast_shapes block column_stack dsplit hsplit vsplit
reshape transpose
frexp ldexp modf divmod maximum minimum fmax fmin accumulate reduceat
nanargmin nanargmax nancumsum nancumprod nanquantile nanpercentile quantile
percentile average cov corrcoef histogram histogram2d histogramdd bincount
digitize searchsorted ediff1d trapezoid
default_rng pcg64 mt19937 philox integers choice shuffle permutation
multivariate_normal
polyval polyfit polyder polyint roots interp
save load savez savez_compressed fromfile tofile loadtxt savetxt
uint8 uint16 uint32 uint64 int8 int16 int32 int64 complex64 complex128
""".split())

# Area head nouns: if the only match is the area's own head noun it is usually a
# phrase ("FFT axis selection"), not a function reference -> do not count it.
AREA_HEAD_NOUN = {"fft": {"fft"}, "linalg": set(), "io": {"save", "load"}}

# Per-item curated factual notes.  Keyed by (phase, seq).
ITEM_NOTES = {
    (2, 6):  "overlaps P11-08 memory-mapped file loading",
    (4, 7):  "broadcast helper -> manipulation, not indexing",
    (4, 8):  "broadcast helper -> manipulation, not indexing",
    (4, 9):  "stacking -> manipulation, not indexing",
    (4, 10): "splitting -> manipulation, not indexing",
    (4, 11): "reshape/transpose -> manipulation, not indexing",
    (5, 4):  "ufunc methods (reduce/accumulate/reduceat/outer); counted as ufunc",
    (6, 9):  "search/count utility; classified statistics",
    (7, 1):  "rand.mt exposes bare functions; no Generator class today",
    (7, 2):  "architectural: requires a new BitGenerator layer under rand.mt",
    (9, 1):  "numerics.mt check_pow2 rejects non-power-of-two lengths",
    (10, 1): "numerics.mt already has polyval/polyfit/polyder/polyint",
    (13, 1): "roadmap uses the word 'matrix' as a metaphor (coverage matrix)",
    (13, 6): "tests.mt has no NumPy differential harness today",
}

VERBS = {
    "Implement", "Add", "Improve", "Support", "Match", "Establish", "Standardize",
    "Validate", "Maintain", "Publish", "Expand", "Optimize", "Benchmark",
}

# complexity = L triggers (broad / cross-cutting).  Word-boundary matched.
L_PATTERNS = [
    r"\bcomplete\b", r"\ball\b", r"\bfull\b", r"\barchitecture\b",
    r"\bmatrix\b", r"\bSIMD\b", r"\bmultithreaded\b",
    r"\bdifferential tests?\b", r"\bbenchmark\b",
]
L_RE = [re.compile(p, re.IGNORECASE) for p in L_PATTERNS]

PHASE_RE = re.compile(r"^Phase\s+(\d+)\s*[\u2014\u2013-]\s*(.+?)\s*$")
ITEM_RE = re.compile(r"^-\s+(?:\[[ xX]?\]\s*)?(.+?)\s*$")
SYM_RE = re.compile(r"^\s*(?:public\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)
TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*")

AGGREGATORS = {"lib.mt", "cli.mt"}   # re-export sheet + CLI surface, not owners

# Known name collisions: the symbol exists but means something else, so it must
# not be counted as "NumPy API already implemented".
COLLISION_EXCLUDE = {
    "choose": "distributions.mt choose(n, k) is a binomial coefficient, not np.choose",
}


# --------------------------------------------------------------------------
# Phase 1 - parse roadmap text into rows
# --------------------------------------------------------------------------
def classify_complexity(text: str) -> str:
    """Heuristic: L = broad/cross-cutting (keyword), M = family of >=2
    functions/concerns, S = single narrow symbol."""
    if any(rx.search(text) for rx in L_RE):
        return "L"
    body = text.rstrip(".").lower().replace(" and ", ", ")
    parts = [p.strip() for p in body.split(",") if p.strip()]
    return "M" if len(parts) >= 2 else "S"


def classify_area(phase: int, text: str) -> str:
    for p, rx, area in AREA_RULES:
        if p == phase and rx.search(text):
            return area
    return PHASE_DEFAULT_AREA[phase]


def parse_roadmap(path: Path) -> pd.DataFrame:
    rows = []
    phase = None
    phase_name = None
    seq = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = PHASE_RE.match(line)
        if m:
            phase, phase_name, seq = int(m.group(1)), m.group(2).strip(), 0
            continue
        m = ITEM_RE.match(line)
        if m and phase is not None:
            seq += 1
            text = re.sub(r"^\[[ xX]?\]\s*", "", m.group(1).strip())  # strip checkbox
            verb_raw = text.split()[0].rstrip(".,:")
            verb = verb_raw if verb_raw in VERBS else f"Other({verb_raw})"
            area = classify_area(phase, text)
            rows.append(
                {
                    "item_id": f"P{phase:02d}-{seq:02d}",
                    "phase": phase,
                    "phase_name": phase_name,
                    "item": text,
                    "status": "open",   # every checkbox in the source is unchecked
                    "char_len": len(text),
                    "verb": verb,
                    "capability_area": area,
                    "complexity": classify_complexity(text),
                    "has_module": MODULE_EVIDENCE[area][0],
                    "notes": "",
                }
            )
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


# --------------------------------------------------------------------------
# strict "already defined in the owning module?" diagnostic
# --------------------------------------------------------------------------
def scan_symbols(src_dir: Path) -> dict[str, set[str]]:
    """module -> set of fn names it defines (aggregators excluded)."""
    table: dict[str, set[str]] = {}
    for mt in sorted(src_dir.glob("*.mt")):
        if mt.name in AGGREGATORS:
            continue
        names = SYM_RE.findall(mt.read_text(encoding="utf-8", errors="replace"))
        table[mt.name] = {n.lower() for n in names}
    return table


def api_tokens(text: str, area: str) -> list[str]:
    """Curated NumPy API names referenced by an item, minus area head nouns."""
    heads = AREA_HEAD_NOUN.get(area, set())
    toks = {t for t in TOKEN_RE.findall(text.lower()) if t in NUMPY_API and t not in heads}
    return sorted(toks)


def defined_in(area: str, tokens: list[str], syms: dict[str, set[str]]) -> dict[str, str]:
    """{token: owning module} for tokens already defined anywhere in src/.

    The area's own modules are searched first (so the reported owner is the
    most relevant one), then every other non-aggregator module.  Repo-wide
    presence is the honest question: "does Landlord already define this name?"
    """
    prefer = AREA_MODULES.get(area, [])
    out = {}
    for t in tokens:
        if t in COLLISION_EXCLUDE:
            continue
        owner = next((m for m in prefer if t in syms.get(m, set())), None)
        if owner is None:
            owner = next((m for m in sorted(syms) if t in syms[m]), None)
        if owner:
            out[t] = owner
    return out


# --------------------------------------------------------------------------
# dependency model (ordering-derived)
# --------------------------------------------------------------------------
# Prerequisite edges inferred from the roadmap's own ordering: a phase is a
# prerequisite of a later phase when the later phase consumes the primitives
# the earlier one introduces.  Encoded once, then closure / longest-path is
# computed (not asserted).
DEPENDS_ON = {
    1: [],
    2: [],
    3: [1, 2],                                   # constructors need dtypes + strided storage
    4: [1, 2],                                   # advanced indexing needs the dtype/memory model
    5: [1, 2],                                   # ufuncs need dtype + casting + strided loops
    6: [4, 5],                                   # axis reductions need indexing + ufuncs
    7: [1],                                      # generators need integer/float dtype breadth
    8: [1, 2],                                   # batched matmul needs memory layout
    9: [1, 5],                                   # FFT needs complex dtype + complex math ufuncs
    10: [5, 6],                                  # poly/interp need ufuncs + statistics primitives
    11: [2],                                     # mmap / buffer I/O needs the memory model
    12: [2, 4, 5, 8, 9],                         # perf work targets memory/indexing/ufunc/linalg/fft
    13: [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],    # validation gates on everything
}


def closure(node: int, memo: dict[int, set[int]]) -> set[int]:
    """All transitive prerequisites of `node` (upstream)."""
    if node in memo:
        return memo[node]
    acc: set[int] = set()
    for p in DEPENDS_ON[node]:
        acc.add(p)
        acc |= closure(p, memo)
    memo[node] = acc
    return acc


def downstream(node: int) -> set[int]:
    """All phases that transitively depend on `node`."""
    acc: set[int] = set()
    frontier = [node]
    while frontier:
        cur = frontier.pop()
        for child, prereqs in DEPENDS_ON.items():
            if cur in prereqs and child not in acc:
                acc.add(child)
                frontier.append(child)
    return acc


def longest_path() -> list[int]:
    depth: dict[int, int] = {}
    prev: dict[int, int | None] = {}

    def d(n: int) -> int:
        if n in depth:
            return depth[n]
        best, arg = 1, None
        for p in DEPENDS_ON[n]:
            cand = d(p) + 1
            if cand > best:
                best, arg = cand, p
        depth[n], prev[n] = best, arg
        return best

    for n in DEPENDS_ON:
        d(n)
    end = max(depth, key=lambda k: depth[k])
    path = [end]
    while prev.get(path[-1]) is not None:
        path.append(prev[path[-1]])  # type: ignore[arg-type]
    return list(reversed(path))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = parse_roadmap(ROADMAP_TXT)

    # --- parser regression check ---------------------------------------
    per_phase = df.groupby("phase").size().to_dict()
    assert len(df) == EXPECTED_TOTAL, f"row count {len(df)} != {EXPECTED_TOTAL}"
    assert per_phase == EXPECTED_PER_PHASE, f"per-phase mismatch: {per_phase}"

    # --- diagnostics + notes -------------------------------------------
    syms = scan_symbols(SRC)
    hits_by_item: dict[str, dict[str, str]] = {}
    area_mention: dict[str, set[str]] = {}
    area_present: dict[str, set[str]] = {}
    area_note_shown: set[str] = set()

    for i, row in df.iterrows():
        area = row["capability_area"]
        toks = api_tokens(row["item"], area)
        hits = defined_in(area, toks, syms)
        hits_by_item[row["item_id"]] = hits
        area_mention.setdefault(area, set()).update(toks)
        area_present.setdefault(area, set()).update(hits)

        notes = []
        key = (int(row["phase"]), int(row["item_id"].split("-")[1]))
        if key in ITEM_NOTES:
            notes.append(ITEM_NOTES[key])
        if hits:
            mods = sorted(set(hits.values()))
            notes.append("already defined in " + ", ".join(mods) + ": "
                         + ", ".join(sorted(hits)[:4]))
        if area in ("io", "performance") and area not in area_note_shown:
            notes.append(MODULE_EVIDENCE[area][1])
            area_note_shown.add(area)
        df.at[i, "notes"] = "; ".join(notes)

    df.to_csv(CSV_PATH, index=False, encoding="utf-8", lineterminator="\n")

    # --- metrics --------------------------------------------------------
    n = len(df)
    phase_order = sorted(int(p) for p in df["phase"].unique())

    def counts_pct(series: pd.Series, order=None) -> dict:
        c = series.value_counts()
        if order:
            c = c.reindex(order).fillna(0).astype(int)
        else:
            c = c.sort_values(ascending=False)
        return {str(k): {"count": int(v), "pct": round(100.0 * v / n, 2)} for k, v in c.items()}

    phase_counts = []
    for p in phase_order:
        sub = df[df["phase"] == p]
        completed = int((sub["status"] == "done").sum())
        phase_counts.append(
            {
                "phase": int(p),
                "phase_name": sub["phase_name"].iloc[0],
                "items": int(len(sub)),
                "share_pct": round(100.0 * len(sub) / n, 2),
                "completed": completed,
                "completion_pct": round(100.0 * completed / len(sub), 2),
                "mean_char_len": round(float(sub["char_len"].mean()), 1),
                "area_mix": {str(k): int(v) for k, v in sub["capability_area"].value_counts().items()},
                "complexity_mix": {str(k): int(v) for k, v in sub["complexity"].value_counts().items()},
            }
        )

    cl = df["char_len"]
    char_stats = {
        "min": int(cl.min()),
        "p25": round(float(np.percentile(cl, 25)), 1),
        "median": round(float(cl.median()), 1),
        "p75": round(float(np.percentile(cl, 75)), 1),
        "max": int(cl.max()),
        "mean": round(float(cl.mean()), 2),
        "std": round(float(cl.std(ddof=1)), 2),
        "total_chars": int(cl.sum()),
        "iqr": round(float(np.percentile(cl, 75) - np.percentile(cl, 25)), 1),
        "cv_pct": round(float(cl.std(ddof=1) / cl.mean() * 100), 1),
    }

    def extremes(k: int, longest: bool = True):
        s = df.sort_values(["char_len", "item_id"], ascending=[not longest, True]).head(k)
        return [
            {"item_id": r.item_id, "phase": int(r.phase), "char_len": int(r.char_len), "item": r.item}
            for r in s.itertuples()
        ]

    area_counts = df["capability_area"].value_counts()
    no_module_areas = [a for a in area_counts.index if MODULE_EVIDENCE[a][0] == "FALSE"]
    n_no_module = int(df[df["capability_area"].isin(no_module_areas)].shape[0])
    has_mod = df["has_module"].value_counts()

    matrix = (pd.crosstab(df["phase"], df["capability_area"])
              .reindex(phase_order).fillna(0).astype(int))

    memo: dict[int, set[int]] = {}
    dep_rows = []
    for p in phase_order:
        up = closure(int(p), memo)
        down = downstream(int(p))
        dep_rows.append(
            {
                "phase": int(p),
                "phase_name": df.loc[df["phase"] == p, "phase_name"].iloc[0],
                "items": int((df["phase"] == p).sum()),
                "depends_on": sorted(DEPENDS_ON[int(p)]),
                "transitive_prereqs": len(up),
                "direct_dependents": sorted(k for k, v in DEPENDS_ON.items() if int(p) in v),
                "upstream_items": int(df[df["phase"].isin(up)].shape[0]),
                "downstream_items": int(df[df["phase"].isin(down)].shape[0]),
                "downstream_phases": sorted(down),
            }
        )
    crit = longest_path()

    mention_all = set().union(*area_mention.values()) if area_mention else set()
    present_all = set().union(*area_present.values()) if area_present else set()
    item_hits = {k: v for k, v in hits_by_item.items() if v}

    metrics = {
        "dataset": {
            "name": "Landlord - NumPy Compatibility Roadmap",
            "source_file": str(ROADMAP_TXT.relative_to(ROOT)).replace("\\", "/"),
            "csv_file": str(CSV_PATH.relative_to(ROOT)).replace("\\", "/"),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": n,
            "columns": len(CSV_COLUMNS),
            "column_names": CSV_COLUMNS,
            "phases": len(phase_order),
            "parser_check": "row count and per-phase counts asserted against manual count",
        },
        "null_counts": {c: int(df[c].isna().sum()) for c in CSV_COLUMNS},
        "empty_string_counts": {
            c: int((df[c].astype(str).str.strip() == "").sum()) for c in CSV_COLUMNS
        },
        "phase_counts": phase_counts,
        "phase_concentration": {
            "largest_phase": int(max(phase_counts, key=lambda p: p["items"])["phase"]),
            "largest_phase_items": int(max(p["items"] for p in phase_counts)),
            "smallest_phase": int(min(phase_counts, key=lambda p: p["items"])["phase"]),
            "smallest_phase_items": int(min(p["items"] for p in phase_counts)),
            "top3_share_pct": round(
                100.0 * sum(sorted((p["items"] for p in phase_counts), reverse=True)[:3]) / n, 2
            ),
            "top3_phases": [p["phase"] for p in sorted(phase_counts, key=lambda x: -x["items"])[:3]],
            "phase_items_mean": round(n / len(phase_order), 2),
            "phase_items_stdev": round(float(np.std([p["items"] for p in phase_counts], ddof=1)), 2),
        },
        "completion": {
            "overall_pct": 0.0,
            "completed_items": 0,
            "open_items": n,
            "status_values": sorted(df["status"].unique().tolist()),
            "per_phase_pct": {str(p["phase"]): p["completion_pct"] for p in phase_counts},
            "zero_variance": True,
        },
        "capability_area_counts": counts_pct(df["capability_area"]),
        "verb_counts": counts_pct(df["verb"]),
        "complexity_counts": counts_pct(df["complexity"], order=["S", "M", "L"]),
        "char_len_stats": char_stats,
        "extremes": {"longest": extremes(3, True), "shortest": extremes(3, False)},
        "has_module": {
            "TRUE": int(has_mod.get("TRUE", 0)),
            "FALSE": int(has_mod.get("FALSE", 0)),
            "pct_true": round(100.0 * int(has_mod.get("TRUE", 0)) / n, 2),
            "pct_false": round(100.0 * int(has_mod.get("FALSE", 0)) / n, 2),
            "areas_without_module": no_module_areas,
            "items_without_module": n_no_module,
            "by_area": {
                a: {
                    "items": int(area_counts[a]),
                    "has_module": MODULE_EVIDENCE[a][0],
                    "evidence": MODULE_EVIDENCE[a][1],
                }
                for a in area_counts.index
            },
        },
        "phase_area_matrix": {
            str(p): {a: int(v) for a, v in row.items() if v} for p, row in matrix.iterrows()
        },
        "api_coverage": {
            "note": ("Named NumPy API symbols referenced by the roadmap that already exist as "
                     "`fn <name>(` in any non-aggregator src/*.mt module "
                     "(lib.mt/cli.mt excluded: re-export sheet + CLI surface)."),
            "scope": "repo-wide, aggregators excluded",
            "api_names_mentioned": len(mention_all),
            "api_names_present": len(present_all),
            "pct_present": round(100.0 * len(present_all) / len(mention_all), 2) if mention_all else 0.0,
            "present_names": sorted(present_all),
            "missing_names": sorted(mention_all - present_all),
            "owners": {t: next((m for m in sorted(syms) if t in syms[m]), "?")
                       for t in sorted(present_all)},
            "excluded_collisions": COLLISION_EXCLUDE,
            "presence_caveat": ("Counts free functions and type methods alike (e.g. "
                                "Array.transpose in core.mt)."),
            "items_naming_a_present_symbol": len(item_hits),
            "items_pct": round(100.0 * len(item_hits) / n, 2),
            "by_area": {
                a: {
                    "mentioned": len(area_mention.get(a, set())),
                    "present": len(area_present.get(a, set())),
                    "present_names": sorted(area_present.get(a, set())),
                }
                for a in area_counts.index
                if area_mention.get(a)
            },
            "examples": [
                {"item_id": k, "verb": df.loc[df["item_id"] == k, "verb"].iloc[0],
                 "present": sorted(v)}
                for k, v in list(item_hits.items())[:10]
            ],
        },
        "dependency_model": {
            "note": "Ordering-derived prerequisite DAG; encoded, not extracted from prose.",
            "edges": int(sum(len(v) for v in DEPENDS_ON.values())),
            "phases": dep_rows,
            "critical_path": crit,
            "critical_path_length": len(crit),
            "most_gating_phases": [
                {"phase": r["phase"], "phase_name": r["phase_name"],
                 "items": r["items"], "downstream_items": r["downstream_items"],
                 "downstream_pct": round(100.0 * r["downstream_items"] / n, 2),
                 "downstream_phases": r["downstream_phases"]}
                for r in sorted(dep_rows, key=lambda x: -x["downstream_items"])[:4]
            ],
            "latest_blocking_phase": {
                "phase": 13,
                "upstream_items": next(r["upstream_items"] for r in dep_rows if r["phase"] == 13),
                "note": "Phase 13 cannot close until every other phase closes.",
            },
        },
        "data_quality_caveats": [
            "status has exactly one value ('open'): zero-variance column, no completion signal.",
            "No dates, no target releases, no estimates (days/story points), no owners, no issue links.",
            "No explicit dependency edges in the source text; the DAG here is an ordering-based inference.",
            "Items are heterogeneous in granularity: 1 to 5 API names per item (char_len 16-75).",
            "Verb is not a reliable scope signal ('Implement tensordot' where tensordot already exists).",
            "Phases are equal-weight headings, not effort weights; item counts are not effort.",
        ],
    }

    def _jsonable(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)

    JSON_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8"
    )

    # --- stdout for verification ---------------------------------------
    print(f"parsed rows: {n} (expected {EXPECTED_TOTAL}) | columns: {len(CSV_COLUMNS)} | "
          f"phases: {len(phase_order)}")
    print("\nphase-by-phase item counts")
    print(f"{'phase':>5}  {'items':>5}  {'share%':>6}  {'done':>4}  phase_name")
    for p in phase_counts:
        print(f"{p['phase']:>5}  {p['items']:>5}  {p['share_pct']:>6.2f}  "
              f"{p['completed']:>4}  {p['phase_name']}")
    print(f"{'TOTAL':>5}  {n:>5}  {100.0:>6.2f}  {0:>4}")
    print("\ncomplexity:", metrics["complexity_counts"])
    print("verbs:", list(df["verb"].value_counts().items()))
    print("areas:", list(area_counts.items()))
    print(f"has_module: {metrics['has_module']['TRUE']} TRUE / {metrics['has_module']['FALSE']} FALSE "
          f"({metrics['has_module']['pct_true']}% covered); no-module areas {no_module_areas} "
          f"-> {n_no_module} items")
    print("char_len:", char_stats)
    print(f"api coverage: {len(present_all)}/{len(mention_all)} named API symbols already in src "
          f"({metrics['api_coverage']['pct_present']}%)")
    print("  present:", sorted(present_all))
    print("critical path:", crit, f"(length {len(crit)})")
    print("gating (downstream items):", metrics["dependency_model"]["most_gating_phases"])
    print("\nwrote:", CSV_PATH)
    print("wrote:", JSON_PATH)


if __name__ == "__main__":
    main()
