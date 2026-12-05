# SPID3R data stack — integration & parity roadmap

*Status 2026-12-05. Covers `landlord` (NumPy equivalent), `bhalu`
(scikit-learn equivalent), and the `spid3r` runtime they both sit on.*

## Snapshot

| | landlord 0.5.0 | bhalu 0.3.1 |
|---|---|---|
| modules | 28 | 22 |
| exports | 675 | 346 fns / 178 classes |
| suites | 737 selftest · 409 differential · 11×3 engines · **136 vs real NumPy** | 23 suites |
| registry | 0.5.0 published (trust root healthy) | 0.3.1 published |

The honest position: **semantically** close to NumPy/scikit-learn,
**operationally** far from them. Every remaining gap below is either a
runtime limitation, an API-width gap, or an ergonomics gap — no known
correctness defects.

## How to read this plan

- Phases are ordered by **dependency**, not by size.
- Effort: **S** < 1 day · **M** days · **L** weeks · **XL** needs the
  spid3r toolchain itself.
- Every phase ends with all four gates green plus a cross-check extension
  covering whatever it added.

## Ground rules (unchanged)

1. `bhalu → landlord`, one way. landlord never imports bhalu.
2. Numeric/array work → landlord; ML → bhalu. Nothing duplicated.
3. No release without the four gates green.
4. Registry order: **landlord first, then bhalu.**
5. `spkg publish` must never rotate the trust root — `SPID3R_SIGN_KEY`
   must be set, and `registry.pub` must be byte-identical before and after.

---

## Phase 0 — hygiene (no runtime work, blocking nothing else)

| id | item | why | effort |
|---|---|---|---|
| P0.1 | **Restore the registry signing key.** `spkg publish` generated a key and rewrote `registry.pub` (b3e682e6… → 2823046…), which would have invalidated all 11 published releases. Reverted before pushing. Needs `SPID3R_SIGN_KEY` holding the seed for `b3e682e6…`, then re-publish landlord 0.5.0 + bhalu 0.3.1. | a registry whose own releases don't verify is worse than an empty one | S |
| P0.2 | **Fill the CI placeholder.** `.github/workflows/ci.yml` fails loudly at the Spid3r install step by design. Replace with the real installer once one is publishable. | the 136-check gate is not actually enforced yet | S |
| P0.3 | **Signature check in CI.** A step that verifies every `packages/*/*/sha256.txt.sig` against `registry.pub` would have caught the rotation before it reached a push. | the failure mode was invisible to `spkg publish` itself | S |
| P0.4 | **Cross-check for bhalu.** bhalu has no NumPy-derived differential harness. Even a 20-check harness over preprocessing + metrics would catch a shared-misconception bug in the ML layer. | the tool that found 5 landlord defects does not exist for bhalu | M |
| P0.5 | **Release discipline.** Dependency-only upgrades get a patch bump and a re-vendor (the 0.3.1 pattern), never a republish of an existing version. | registry versions are immutable; republishing would fail | S |

---

## Phase R — runtime prerequisites (spid3r toolchain; the critical path)

Everything in Phases L3/L4/L7 and B7/B8 is blocked here. These are **not**
landlord or bhalu work; they belong in the `spid3r` repository.

| id | runtime gap | unlocks | effort |
|---|---|---|---|
| R1 | **Operator dispatch** — operators don't reach class methods, so no `out=`/`where=` ufunc args and no `a += 1` (LB-32) | in-place ufuncs, less allocation, `__iadd__` semantics | XL |
| R2 | **Buffer protocol + strided views** — slicing copies; no zero-copy views, no Fortran order, no `memmap` (LB-33) | views, `.T` without copy, `as_strided`, broadcasting views, arrays larger than memory | XL |
| R3 | **Complex primitive** — no `complex64/128`; FFTs use a `(…, 2)` real axis (LB-34) | real complex dtype end-to-end, complex FFTs without the pair trick | XL |
| R4 | **128-bit integer state** — PCG64/PCG64DXSM/Philox need it (LB-35) | numpy's modern default generator | XL |
| R5 | **Native backend stability** — it panics compiling parts of bhalu, so `ml` is VM-only; ~40× speedup is sitting unused (LB-36) | bhalu targeting native; the single biggest performance lever available without SIMD | XL |
| R6 | **SIMD / vector kernels** (LB-37) | NumPy-class elementwise throughput | XL |

---

## Phase L — landlord API & capability

### L1 · widen the deliberately narrow APIs (no runtime dependency)

These are real NumPy semantics the current signatures can't express. Each is
independently shippable and each needs a cross-check case added the same day.

| id | today | target | effort |
|---|---|---|---|
| L1.1 | `dot(a, b) -> float` (flattened scalar) | matrix `dot` semantics; keep the scalar form under a distinct name or make it dispatch on ndim | M |
| L1.2 | `percentile(a, q: float)` — no axis, no interpolation choice | `q` as scalar **or** list, `axis`, `method` (linear/lower/higher/midpoint/nearest) | M |
| L1.3 | `cov(x, y) -> float`, `corrcoef(x, y) -> float` | matrix output with `rowvar`, `bias`, `ddof`, `fweights`/`aweights` | M |
| L1.4 | `tensordot(a, b, axes: int)` | tuple `axes` form (`([0,1],[2,0])`) | M |
| L1.5 | `einsum(spec, ops)` — max 2 operands, no ellipsis | n operands, `...`, `optimize=` reusing `einsum_path` | L |
| L1.6 | `norm(a, ord)` — subset of ords | 0, ±1, ±2, ±inf, Frobenius, spectral, nuclear; `axis=` for row/column norms | M |
| L1.7 | `histogram` has no automatic bin strategies | `bins='auto'|'fd'|'sturges'|'scott'`, `histogram_bin_edges` | S |
| L1.8 | `genfromtxt` / `fromfile` missing; `loadtxt` is strict | missing-value handling, delimiter autodetect, `max_rows` | M |
| L1.9 | set ops unverified | `unique(axis=)`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d` | S |
| L1.10 | `linspace`/`arange` edge behaviour untested | float-step `arange` endpoint semantics, `num`-only `linspace` overload | S |

### L2 · complex dtype (depends R3)

`complex64/128` as a first-class storage kind, threaded through `array`,
`astype`, ufuncs, reductions, `fft`, `linalg` (eigenvectors become complex),
and `npio` descriptors. Until R3 lands, keep the `(…, 2)` convention as the
documented contract — it is correct, just not `complex`.

### L3 · strided views (depends R2)

`reshape` returning views, negative-step slicing, `.T` without copy,
`broadcast_to`, `as_strided`, `diagonal`/`trace` on views, and `memmap`.
landlord's flat row-major storage stays the backing store; views become an
index description rather than a copy.

### L4 · sparse arrays (depends R2)

CSR/CSC/COO on top of the view machinery. Purpose is **not** to be scipy.sparse
— it is to make `OneHotEncoder` on a high-cardinality column survivable in
bhalu, which is the single largest practical blocker for real tabular work.

### L5 · datetime64 / timedelta64 (no runtime dependency, M)

Own epoch-based integer representation, unit-tagged (`s`/`ms`/`us`/`ns`),
arithmetic, casting rules, and `datetime64` support in `npyio`.

### L6 · BLAS-grade kernels (depends R6)

After R6: replace the hand-rolled loops in `linalg`/`reduce` with vector
kernels, and add a real threading story. Without R6 this is **not attempted**
— a pure-Spid3r BLAS rewrite would be slower than what exists.

---

## Phase B — bhalu

### B1 · DataFrame wiring — **done**

landlord already ships a DataFrame engine; bhalu now consumes it.

| id | item | effort | status |
|---|---|---|---|
| B1.1 | estimators accept a landlord `Frame` in `fit`/`transform`, not just `NDArray` | M | **done** — `core.to_2d` builds the matrix from `col_names`, rejecting non-numeric columns by name |
| B1.2 | `ColumnTransformer` selectors resolve by **name**, not position | S | **done** — a frame supplies the names, so `feature_names=` is optional |
| B1.3 | fitted models carry feature names; `feature_importance` and `permutation_importance` output named results by default | S | **done** — `feature_names_in_` on every fitted estimator; an explicit argument still wins |
| B1.4 | `get_feature_names_out()` derives from the frame instead of being synthesised | S | **done** — names flow into sub-transformers (and encoders), and `Pipeline.get_feature_names_out()` delegates to its last transformer step |

The structural detail: a `Pipeline` hands its **first** step the caller's object
rather than the normalised matrix, which is what lets a `ColumnTransformer` at
position 0 read a frame's column names.

Coverage: `bhalu/tests/test_frame.mt`, `bhalu/examples/19_frame_pipeline.mt`.

### B2 · breadth and semantics gaps (no runtime dependency)

| id | item | effort | status |
|---|---|---|---|
| B2.1 | multi-label metrics (`hamming_loss`, `f1` micro/macro/samples, label-ranking) | M | **partial** — `hamming_loss` and micro/macro/weighted/samples PRF over indicator matrices; label-ranking losses still missing |
| B2.2 | `warm_start` for trees/forests/boosting | M | **done** — forests, extra trees, gradient boosting and bagging extend a fit; `AdaBoost*` and `HistGradientBoosting*` still reset |
| B2.3 | `sample_weight` audit — support it wherever it is statistically meaningful, and make `get_params()` tell the truth about which estimators have it | M |
| B2.4 | tuned default hyper-parameters, backed by a benchmark suite rather than judgement | L |
| B2.5 | ONNX/PMML export | L |

### B3 · performance (depends on runtime)

| id | item | blocked by |
|---|---|---|
| B3.1 | target the native backend | R5 |
| B3.2 | sparse-input support in preprocessing and the linear/tree families | L4 |
| B3.3 | transformer at real scale | R6 (1.1M mult-add/s is a hard ceiling) |

---

## Phase X — cross-package integration

| id | item | effort |
|---|---|---|
| X1 | **contract tests**: bhalu round-trips models through landlord's `.npy`/`.npz` byte-exactly | S |
| X2 | landlord `Frame` → bhalu `Pipeline`/`ColumnTransformer` end-to-end example in both repos' docs | S |
| X3 | one parity-status page consumed by both READMEs instead of two diverging tables | S |
| X4 | registry release automation: a script that publishes landlord, verifies, then bhalu, verifies, then commits the registry — so order and signature can't be gotten wrong by hand | M |

---

## Dependency graph

```
P0 (independent, do now)
L1 (independent, do now)
B1, B2 (independent, do now)

R1 ─┐
R2 ─┼─→ L3 ─→ L4 ─→ B3.2
R3 ─┼─→ L2
R4 ─┤
R5 ─┼─→ B3.1
R6 ─┴─→ L6 ─→ B3.3
```

The critical path is **R2 → L3 → L4 → B3.2**. Everything in P0, L1, B1 and B2
can ship while the runtime work is pending — they need nothing from spid3r.

## Suggested milestones

| milestone | contents | what it buys |
|---|---|---|
| M1 | P0 complete | a registry you can trust, and a CI gate that actually runs |
| M2 | L1 + B1 | API width parity on the existing surface; named columns end to end |
| M3 | B2 complete | bhalu semantics parity on the current estimator set |
| M4 | R2 + L3 | zero-copy views; the biggest single architectural parity step |
| M5 | R5 + B3.1 | bhalu on the native backend (~40×) |
| M6 | L4 + B3.2 | sparse; real high-cardinality tabular work becomes possible |
| M7 | R6 + L6 | NumPy-class throughput |

## Deliberately out of scope

- reimplementing BLAS in pure Spid3r (slower than what exists today)
- GPU
- autograd (meaningless before R1 exists)
- MCMC / GAM / mixed models / survival analysis (separate libraries by design)

## Definition of done for any item

1. Implementation in the right repo per the ground rules.
2. All four landlord gates green, or all 22 bhalu suites green.
3. A cross-check case (or suite) covering the new behaviour, so it cannot
   regress silently.
4. `docs/roadmap-status.md` (landlord) or `documentation/limitations.md`
   (bhalu) updated in the same commit.
5. Registry releases in order: landlord, verify signature, bhalu, verify,
   commit the registry.
