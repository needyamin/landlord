# Roadmap completion status — landlord 0.6.0

Maps the 13-phase NumPy compatibility roadmap (`analysis/landlord_numpy_roadmap.csv`,
profiled in `analysis/profile_summary.md`) to what actually ships in 0.6.0.
The profiling artifacts are left untouched: they describe the pre-work state.

Related: [`plan.html`](plan.html) is the interactive checklist (section 06 is
this batch), [`documents.html`](documents.html) is the generated API reference.

**Headline:** 8 of 13 phases are implemented to a usable depth; 2 are partially
implemented and honestly bounded by the runtime; 3 are structural work that the
language cannot express yet (strided views, SIMD/threads, complex dtype).

| Phase | Items | Status in 0.6.0 | Where |
|---|---|---|---|
| 1 Advanced data types | 8 | **done except complex** — int8–64, uint8–64, float16/32/64, wrapping astype, promote_types, casting modes | `core.mt` |
| 2 Memory management | 9 | **blocked** — no views, strides or mmap in the runtime (LB-33) | — |
| 3 Array creation | 9 | **done** — empty, identity, diagflat, tri, triu/tril_indices, indices, fromfunction, fromiter, frombuffer, geomspace | `creation.mt` |
| 4 Advanced indexing | 11 | **done** — take/put_along_axis, ix_, choose_index, extract, place, putmask, broadcast_arrays, block, column_stack, h/v/dsplit | `advanced.mt` |
| 5 Ufuncs | 12 | **partial** — frexp, ldexp, modf, divmod, fmax, fmin, reduce/accumulate/outer/at; `out=` and `where=` still impossible without operator dispatch (LB-32) | `ufunc.mt` |
| 6 Reductions & statistics | 10 | **done** — nanquantile, nancumsum/prod, average(weights), histogram (now also with `bins="auto"/"fd"/"sturges"/"scott"/"sqrt"/"doane"/"rice"`), histogram_bin_edges, histogramdd, searchsorted, ediff1d, trapezoid | `aggx.mt` |
| 7 Random | 10 | **partial** — SeedSequence, PCG32, MT19937 (bit-identical to numpy `RandomState`, verified by `tools/crosscheck_numpy.py`), Generator with 14 methods; PCG64/PCG64DXSM/Philox need a 128-bit state the runtime lacks | `random.mt` |
| 8 Linear algebra | 14 | **done** — inner, vdot, multi_dot, general einsum (any operand count, `...` broadcasting, accepted `optimize=`), einsum_path, tensordot with explicit axis pairs, batched matmul, numpy-style `dot` ndim dispatch (legacy scalar form stays as `vdot`) | `linalgx.mt`, `linalg.mt` |
| 9 FFT | 10 | **done** — fftn/ifftn/rfftn/irfftn, hfft/ihfft, fftfreq/rfftfreq, axis selection, arbitrary lengths (already present) | `fftx.mt` |
| 10 Polynomials | 8 | **done** — polyadd/sub/mul/div/pow, polycompanion, polyfromroots, polytrim, deriv/integ | `poly.mt` |
| 11 I/O | 10 | **done** — byte-exact .npy and .npz, loadtxt/savetxt, genfromtxt/fromfile (binary and text), n-D and all integer/float dtypes | `npyio.mt` |
| 12 Performance | 10 | **partial** — no SIMD or threads (runtime); benchmark and chunking already present | `cli.mt bench` |
| 13 Compatibility & validation | 10 | **done** — differential suite 337 → 547 checks, plus `tools/crosscheck_numpy.py`: 266 checks whose expectations come from a real NumPy install (found 9 real defects, see below) | `tests/`, `tools/crosscheck_numpy.py` |

## Verified against numpy

- `MT19937(seed).random()` — the raw 32-bit stream and the 53-bit doubles are
  bit-identical to `numpy.random.RandomState(seed)` for seeds 0 and 42.
- `.npy` files written here load in numpy (float64/32, int8–64, uint8–64, bool,
  rank 1–3) and numpy-written files load here; `.npz` archives interoperate both
  ways.
- `fftn`, `rfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq` outputs match
  `numpy.fft` to 1e-7 on the fixtures used in the self-test.
- File IO is cross-checked with real files: the differential tool writes text
  fixtures with `np.savetxt` and binary fixtures with `ndarray.tofile`, then
  the generated Spid3r program reads them with `loadtxt`/`genfromtxt`/`fromfile`
  and is compared against `np.loadtxt`/`np.genfromtxt`/`np.fromfile` (20 new
  cases, including all six binary dtypes and a names= DataFrame).
- dtype casting: `astype(uint8)` on 300 → 44, `int8` on −129 → 127, float32
  rounding of 0.1 → 0.10000000149011612.

## Deliberate divergences (documented, not bugs)

- `a.dtype` is the storage kind (`float`/`int`/`bool`); `dtype_of(a)` is the
  numpy name. Keeps every existing fast path valid.
- `choose` remains the binomial coefficient; numpy's `choose` ships as
  `choose_index`.
- `triu_indices`/`tril_indices` return `list(rows, cols)` instead of a tuple.
- `fromfunction` receives one index **list** (Spid3r closures have fixed arity).
- `savez_compressed` equals `savez`: the runtime's zip writer does not deflate.
- `average(..., returned=true)` returns `map("average", ..., "sum_of_weights", ...)`.
- `genfromtxt` accepts `max_rows` together with `skip_footer` (NumPy forbids
  that combination); the footer is skipped first, then max_rows is applied.
  `invalid_raise=false` skips ragged/unparseable rows as requested here, while
  NumPy only applies that flag to inconsistent column counts. Numeric-looking
  tokens such as `"nan"` parse to their value before missing-token filling.
  The requested default fill is NaN, so with an integer `dtype` a missing
  field becomes 0 after `astype` (NumPy's own integer default is -1).

## L1 batch (stack roadmap)

Nine "no runtime dependency" API-width gaps from `docs/stack-roadmap.md` L1,
all implemented and cross-checked against NumPy:

- **L1.1 `dot` matrix semantics** — `dot` now dispatches on ndim like numpy
  (1-D·1-D → scalar, 2-D·2-D → matrix, 2-D·1-D and 1-D·2-D → 1-D), delegating
  the matrix cases to `matmul`. The previous scalar form was already exported
  as `vdot`, so existing callers keep working; `vdot` also flattens 2-D inputs.
- **L1.2 `percentile` width** — `q` may be a scalar or a list/array; `axis`
  reduces one dimension (`null` flattens) and the quantile dimension is
  prepended to the result shape as numpy does. All five `method` modes
  (`linear`, `lower`, `higher`, `midpoint`, `nearest`, with half-to-even
  rounding for `nearest`) and the legacy `interpolation` argument are
  supported. The scalar-`q` scalar-return form is unchanged.
- **L1.3 `cov` / `corrcoef` matrices** — both now return numpy-shaped
  covariance/correlation matrices with `rowvar`, `bias`, `ddof` and
  `fweights`/`aweights` (combined as `w = fweights * aweights`, numpy's
  `v1/(v1² - ddof·v2)` normalization). A single variable squeezes to a
  scalar, exactly as numpy does. Internal scalar callers now take the
  `[0,1]` element explicitly.
- **L1.9 set operations** — `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`,
  `in1d` (`src/manip.mt`, reusing `unique`). Faithful NumPy semantics
  including the duplicate-carrying `assume_unique=true` result of
  `intersect1d` and the unsorted output of `setdiff1d(..., assume_unique=true)`.
- **L1.7 histogram bin strategies** — `histogram` and the new
  `histogram_bin_edges` accept `bins="auto"|"fd"|"sturges"|"scott"|"sqrt"|"doane"|"rice"`,
  implementing numpy's estimator widths (IQR for FD, `(24*pi/n)^(1/3)*std` for
  Scott, skewness for Doane, and the `auto = min(max(fd, sqrt/2), sturges)`
  rule), including range truncation before estimation and the one-bin
  fallbacks for zero IQR / degenerate data. All seven verified against
  `np.histogram_bin_edges`.
- **L1.10 arange / linspace edges** — float-step `arange` now matches numpy
  bit for bit (length `ceil((stop-start)/step)`, first two samples
  `start` / `start+step`, then `start + i*delta` with numpy's reconstructed
  `delta = (start+step) - start`); `linspace` pins the final sample to `stop`
  exactly when `endpoint=true`. `num=0`/`num=1`/`endpoint=false` behaviour
  already matched and is now pinned by tests.
- **L1.4 `tensordot` axis pairs** — `axes` may be an int (last axes of a vs
  first axes of b) or a pair of axis lists, e.g. `([0,2],[1,0])`, with
  different lengths, negative indices and different operand ranks. The
  output order is numpy's: un-contracted a axes followed by b axes. The
  previous 2-D-only restriction is gone.
- **L1.5 `einsum` n operands + ellipsis** — the facade now routes `einsum`
  through the general engine in `linalgx.mt`: any number of operands,
  `...` broadcast ellipsis (explicit and implicit output), diagonals and
  sums. `optimize=` is accepted for numpy compatibility but **ignored** —
  the engine walks the full index space and has no optimizer. The old
  `einsum_multi` spelling remains as a wrapper.
- **L1.6 `norm` ord range and axis** — vectors support `0`, `±1`, `±2`,
  `±inf` (including `inf()`/`-inf()`), with numpy's reciprocal-sum meaning
  for `ord=-1`; matrices support `1`, `-1`, `2` (largest singular value),
  `-2` (smallest singular value), `±inf`, `"fro"`, `"nuc"` and the
  Frobenius default. `axis=0/1` returns numpy-shaped per-column/per-row
  vector norms. Spectral, smallest-singular-value and nuclear orders use
  the existing Jacobi SVD.
- **L1.8 text IO width** — new `genfromtxt` supports delimiter/whitespace
  splitting, `skip_header`/`skip_footer` (plus the `skiprows` alias),
  `comments`, missing/filling token lists, `invalid_raise`, `max_rows`,
  `dtype` and `names=true` (returns a DataFrame). New `fromfile` reads raw
  little-endian float64/32, int64/32, uint8 and bool (or any core dtype alias)
  in binary mode, or a separated text file in `sep != ""` mode, with `count`
  limiting values. `loadtxt` gains trailing `max_rows` and `comments`
  parameters without changing its existing four positional arguments. All 20
  new paths are cross-checked against NumPy-written files.

A seventh defect surfaced while cross-checking those set operations: feeding
NaN to `unique`, `sort`, `argsort`, `sort_rows` or any of the five set ops
**threw** in `argsort_list` / the set-op comparators, because Spid3r's `<` and
`>` reject NaN outright. A shared `cmp_nan_last` helper now routes NaN last
(the NumPy sort convention) in every comparator, `unique_with_counts`
collapses all NaNs into the single trailing group that NumPy >= 1.21 uses,
and `set_contains` reports NaN as never present — matching `np.isin` and
`np.setdiff1d`, where NaN matches nothing, not even itself. The observable
`set` results now agree with NumPy exactly: `intersect1d([nan,nan,1,nan],
[nan,1]) == [1]`, `union1d(...) == [1,nan]`, `setdiff1d(...) == [nan]`.
Pinned by 7 differential assertions and 7 NumPy-derived cross-check cases.

## Numbers

| metric | before | after |
|---|---|---|
| modules | 19 | 28 |
| facade exports | 569 | 683 |
| public functions | 600 | 709 |
| self-test checks | 630 | 757 |
| differential checks | 337 | 547 |
| NumPy cross-check cases | 0 | 266 |
| examples × 3 engines | 10 | 11 |

## Defects found by the NumPy cross-check

`tools/crosscheck_numpy.py` compares landlord against a real NumPy install
instead of against hand-written constants. Its first run found five defects
that every existing check had passed over -- each one is now covered by a
regression assertion:

| defect | effect | fix |
|---|---|---|
| `fft_core` twiddle used `+sin` instead of `-sin` | `fft`/`ifft`/`fft2`/`ifft2` returned the conjugate of the true transform for even n >= 4. Bluestein (non-pow-2) cancelled the error because conjugation is multiplicative, so only the radix-2 path was wrong and the n=5 spot checks passed. | sign of the twiddle imaginary part |
| `degrees` / `radians` factors swapped | `degrees(x)` returned radians and vice versa | swapped the two conversion constants' bodies |
| `modulo` used truncating `%` | disagreed with `numpy.mod` for opposite-sign operands (C `fmod` vs floor) | floor-based `x - y*floor(x/y)`; int path shifted into the divisor's half |
| `digitize` returned a 0-based bin | off by one from NumPy for every in-range value, `-1` for underflow | count of `edges <= x`, i.e. `searchsorted(..., side="right")` |
| `MT19937.random()` used one 32-bit draw, seeded through `SeedSequence` | 32-bit mantissa instead of NumPy's 53-bit; only seed 0 matched NumPy's stream | two-draw `random_double`; `init_genrand` seeding |
| `round` used half-away-from-zero | ties rounded the wrong way for both signs (`[0.5,1.5,2.5,-0.5]` → `[1,2,3,-1]` vs NumPy's `[0,2,2,-0]`) | shared `round_scalar` now rounds half to even; `rint`/`around` do not exist in this package, so no other helper needed |
| vector `norm(ord=-1)` used `min(|x|)` | matched NumPy only when a zero entry was present; NumPy actually computes `(sum |x|^-1)^-1` | reciprocal-sum formula, with zero entries returning 0 |

`irfft`, `ifft2`, `rfft2` and `irfft2` were also missing (only their forward
counterparts existed) and are now exported, bringing the facade to 681.

A sixth defect was found while implementing the L1 batch: the float-step
`arange` walked the range by repeated addition under `v < stop`, which
diverges from numpy whenever the accumulated value drifts across the `stop`
boundary (e.g. `arange(2.88, 3.38, 0.05)` returned 11 samples where numpy
returns 10). The length is now `ceil((stop-start)/step)` with numpy's exact
sample formula, verified bit-for-bit by the cross-check. `linspace` likewise
now pins its last sample to `stop` exactly (numpy's endpoint behaviour)
instead of accumulating a possible last-ulp drift.
## Eighth divergence found and fixed: `round`

`ll.round` used to round ties **half away from zero**; NumPy uses banker's
rounding (round half to even). `round([0.5, 1.5, 2.5, -0.5])` gave
`[1, 2, 3, -1]` here and `[0, 2, 2, -0]` in numpy 2.5.5. Found while
implementing L1.2 and now fixed: the single shared `round_scalar` helper
rounds half to even via floor/ceil, so every `ll.round` caller (any
`digits`, positive or negative) inherits NumPy's semantics. There are no
separate `rint` or `around` functions in this package. Five NumPy-derived
cross-check cases (both signs, odd/even decimal counts, binary
representation edge cases such as 2.675 and negative decimals) plus 20
differential assertions pin the new behaviour. The percentile `nearest`
path had already implemented banker's rounding locally; it remains correct.

A ninth divergence surfaced while adding L1.6: vector `norm(ord=-1)` used
`min(|x|)`, which agrees with NumPy only when the vector contains a zero.
NumPy computes `(sum |x|^-1)^-1`; the cross-check caught it on a strictly
positive vector and the reciprocal-sum formula is now used (zero entries
still yield 0). Five NumPy-derived cross-check cases and one differential
assertion pin it.
