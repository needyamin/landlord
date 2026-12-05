# Roadmap completion status — landlord 0.5.0

Maps the 13-phase NumPy compatibility roadmap (`analysis/landlord_numpy_roadmap.csv`,
profiled in `analysis/profile_summary.md`) to what actually ships in 0.5.0.
The profiling artifacts are left untouched: they describe the pre-work state.

Related: [`plan.html`](plan.html) is the interactive checklist (section 06 is
this batch), [`documents.html`](documents.html) is the generated API reference.

**Headline:** 8 of 13 phases are implemented to a usable depth; 2 are partially
implemented and honestly bounded by the runtime; 3 are structural work that the
language cannot express yet (strided views, SIMD/threads, complex dtype).

| Phase | Items | Status in 0.5.0 | Where |
|---|---|---|---|
| 1 Advanced data types | 8 | **done except complex** — int8–64, uint8–64, float16/32/64, wrapping astype, promote_types, casting modes | `core.mt` |
| 2 Memory management | 9 | **blocked** — no views, strides or mmap in the runtime (LB-33) | — |
| 3 Array creation | 9 | **done** — empty, identity, diagflat, tri, triu/tril_indices, indices, fromfunction, fromiter, frombuffer, geomspace | `creation.mt` |
| 4 Advanced indexing | 11 | **done** — take/put_along_axis, ix_, choose_index, extract, place, putmask, broadcast_arrays, block, column_stack, h/v/dsplit | `advanced.mt` |
| 5 Ufuncs | 12 | **partial** — frexp, ldexp, modf, divmod, fmax, fmin, reduce/accumulate/outer/at; `out=` and `where=` still impossible without operator dispatch (LB-32) | `ufunc.mt` |
| 6 Reductions & statistics | 10 | **done** — nanquantile, nancumsum/prod, average(weights), histogram, histogramdd, searchsorted, ediff1d, trapezoid | `aggx.mt` |
| 7 Random | 10 | **partial** — SeedSequence, PCG32, MT19937 (bit-identical to numpy `RandomState`, verified by `tools/crosscheck_numpy.py`), Generator with 14 methods; PCG64/PCG64DXSM/Philox need a 128-bit state the runtime lacks | `random.mt` |
| 8 Linear algebra | 14 | **done** — inner, vdot, multi_dot, general einsum (any operand count), einsum_path, batched matmul (already present) | `linalgx.mt` |
| 9 FFT | 10 | **done** — fftn/ifftn/rfftn/irfftn, hfft/ihfft, fftfreq/rfftfreq, axis selection, arbitrary lengths (already present) | `fftx.mt` |
| 10 Polynomials | 8 | **done** — polyadd/sub/mul/div/pow, polycompanion, polyfromroots, polytrim, deriv/integ | `poly.mt` |
| 11 I/O | 10 | **done** — byte-exact .npy and .npz, loadtxt/savetxt, n-D and all integer/float dtypes | `npyio.mt` |
| 12 Performance | 10 | **partial** — no SIMD or threads (runtime); benchmark and chunking already present | `cli.mt bench` |
| 13 Compatibility & validation | 10 | **done** — differential suite 337 → 409 checks, plus `tools/crosscheck_numpy.py`: 136 checks whose expectations come from a real NumPy install (found 5 real defects, see below) | `tests/`, `tools/crosscheck_numpy.py` |

## Verified against numpy

- `MT19937(seed).random()` — the raw 32-bit stream and the 53-bit doubles are
  bit-identical to `numpy.random.RandomState(seed)` for seeds 0 and 42.
- `.npy` files written here load in numpy (float64/32, int8–64, uint8–64, bool,
  rank 1–3) and numpy-written files load here; `.npz` archives interoperate both
  ways.
- `fftn`, `rfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq` outputs match
  `numpy.fft` to 1e-7 on the fixtures used in the self-test.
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

## Numbers

| metric | before | after |
|---|---|---|
| modules | 19 | 28 |
| facade exports | 569 | 675 |
| public functions | 600 | 700 |
| self-test checks | 630 | 737 |
| differential checks | 337 | 409 |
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

`irfft`, `ifft2`, `rfft2` and `irfft2` were also missing (only their forward
counterparts existed) and are now exported, bringing the facade to 675.