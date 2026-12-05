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
| 7 Random | 10 | **partial** — SeedSequence, PCG32, MT19937 (numpy-identical), Generator with 14 methods; PCG64/PCG64DXSM/Philox need a 128-bit state the runtime lacks | `random.mt` |
| 8 Linear algebra | 14 | **done** — inner, vdot, multi_dot, general einsum (any operand count), einsum_path, batched matmul (already present) | `linalgx.mt` |
| 9 FFT | 10 | **done** — fftn/ifftn/rfftn/irfftn, hfft/ihfft, fftfreq/rfftfreq, axis selection, arbitrary lengths (already present) | `fftx.mt` |
| 10 Polynomials | 8 | **done** — polyadd/sub/mul/div/pow, polycompanion, polyfromroots, polytrim, deriv/integ | `poly.mt` |
| 11 I/O | 10 | **done** — byte-exact .npy and .npz, loadtxt/savetxt, n-D and all integer/float dtypes | `npyio.mt` |
| 12 Performance | 10 | **partial** — no SIMD or threads (runtime); benchmark and chunking already present | `cli.mt bench` |
| 13 Compatibility & validation | 10 | **partial** — differential suite 337 → 392 checks, dtype/casting parity verified against numpy; no automated numpy-vs-landlord harness | `tests/` |

## Verified against numpy

- `MT19937(0).random(3)` = `[0.5488, 0.5928, 0.7152]` — identical to
  `numpy.random.RandomState(0)`.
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
| facade exports | 569 | 671 |
| public functions | 600 | 696 |
| self-test checks | 630 | 737 |
| differential checks | 337 | 392 |
| examples × 3 engines | 10 | 11 |
