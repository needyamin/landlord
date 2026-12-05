# Landlord × NumPy Compatibility Roadmap — Profile & EDA

**Source:** `analysis/roadmap_source.txt` (verbatim roadmap) → `analysis/landlord_numpy_roadmap.csv`
**Method:** `analysis/build_profile.py` (pandas). Row count asserted at 132 against a manual per-phase count; 42 items carry evidence notes drawn from `src/*.mt`.

## Dataset overview

One row per roadmap item, 11 columns: 13 phases, 132 items, 5,056 characters of item text. This is a *specification* dataset, not a measurement dataset — one status value (`open`), no timestamps, owners or estimates. The analysis therefore measures **structure** (scope shape, coupling, overlap with existing code), not progress.

| Metric | Value |
|---|---|
| Rows × columns | 132 × 11 |
| Phases | 13 (items 8–14, mean 10.15, sd 1.52) |
| Completion | 0 / 132 (0.0%); 13/13 phases at 0.0% |
| Complexity S / M / L | 51 (38.6%) / 67 (50.8%) / 14 (10.6%) |
| Verbs | Implement 66 (50.0%), Add 34 (25.8%), 11 others (24.2%) |
| Capability areas | 16; linalg 14, ufunc 12, then 7 areas at 10 |
| `has_module` | 112 TRUE (84.9%) / 20 FALSE (15.2%) |
| Named API names already in `src/` | 44 / 123 (35.8%), across 29 items |
| `char_len` | min 16, p25 30, median 37, p75 45, max 75; IQR 15, CV 29.3% |
| Dependency edges / critical path | 32 edges; path 1→4→6→10→13 (5 phases) |

## Key findings

1. **Status is degenerate, so 0.0% is the only honest completion figure.** All 132 items are `open`; the column has zero variance. Any progress visual would be an artefact.

2. **Item counts are near-uniform but effort is not.** Phase sizes span only 8–14 (CV 15%), yet Phase 12 holds 4 of 10 L items (40%) — 3.8× the 10.6% baseline. Nine of 13 phases contain **no** L item, so an item-count plan flattens the risk profile.

3. **Over a third of the named NumPy surface already exists.** 44 of 123 API names the roadmap references are already defined as `fn <name>(` in `src/` — linalg 16/20 (80%), statistics 8/15 (53%), fft 5/17 (29%). Phase 8 is mostly *hardening and wiring*; conversely dtype 0/10, indexing 1/8 and io 0/6 are genuinely empty.

4. **Only two capability areas lack an owning module — both late-phase.** `io` and `performance` (10 items each, 20 total = 15.2%) have `has_module = FALSE`. No `.npy`/`.npz` token exists anywhere in `src/`; `format.mt` is a display formatter (a naming false-friend) and `dataframe.mt`'s file helpers are tabular, not array serialization.

5. **The two highest-leverage phases look the smallest.** Phase 1 (8 items, 6.1%) and Phase 2 (9 items, 6.8%) each gate **105 downstream items (79.5%)**. Phase 1 has zero L items and 7 of 8 in M — the phase whose churn (promotion, casting, strides) ripples into ufuncs, reductions, linalg and FFT reads as "small".

6. **Phase 13 is a release gate, not a workstream.** 122 of 132 items (92.4%) must close first; the critical path is only 5 phases (38% of the roadmap).

7. **Verb is not a scope signal.** 75.8% of items are additive (Implement + Add), but 28 (21.2%) use modify/harden verbs (Improve, Support, Optimize, Match, Standardize, Validate, Maintain). "Implement tensordot" and "Implement einsum" already exist in `linalg.mt` — `Implement` overstates greenfield work.

8. **Text length tracks abstraction and inverts the granularity intuition.** The most abstract phases have the longest items (P13 49.4, P1 49.0 chars); the largest phase is the tersest (P8 31.1). Phase 7 holds both extremes — P07-09 (75 chars, 5 distributions) and P07-06 "Add default_rng." (16) — so within-phase scope variance peaks where the API is most numerous.

## Risk and sequencing

- Front-load P1/P2 (17 items, 12.9%) or accept rework across 79.5% of the backlog.
- P12 depends on five phases and holds 4 of 14 L items; its benchmark item (P12-10) is unmeasurable before P13's differential harness (P13-06) — sequence P13-06 earlier than the roadmap implies.
- P7 needs a `BitGenerator` layer that `rand.mt`'s function-based design lacks: one architectural item, not ten additive ones.
- P11 needs a new module plus a new binary-format surface — the only phase where "create the module" is the whole job.

## What this dataset cannot tell us

No dates, releases, milestones, owners or estimates, so no schedule, velocity or burn-down is derivable. No dependency edges — the DAG above is an ordering-based inference, not extracted from the prose. No effort weights (items ≠ effort), no performance targets (P12 contains no numbers), no acceptance criteria, no status history. And "already implemented" is **name-level, not behaviour-level**: `einsum` accepts at most 2 operands and FFT is radix-2 with power-of-two lengths, so a present symbol can still be an open item at low fidelity.
