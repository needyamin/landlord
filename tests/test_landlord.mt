// tests/test_landlord.mt — cross-engine differential test suite.
//
// `spid3r test` runs this file through the tree interpreter, the VM and the
// native backend and requires byte-identical output, so every check prints a
// deterministic line and the final summary line encodes the totals:
//   RESULT <passed> <failed>
// A non-zero exit comes from throwing on failure.

import "src/lib" as ll;
import "src/rand" as rnd;
import "src/numerics" as num;

let passed: int = 0;
let failed: int = 0;

fn chk(label: string, got, want) {
    if string(got) == string(want) {
        passed += 1;
    } else {
        failed += 1;
        println("FAIL " + label + " got=" + string(got) + " want=" + string(want));
    }
}

fn close(label: string, got: float, want: float) {
    if num.isclose(got, want, 1.0e-6, 1.0e-8) {
        passed += 1;
    } else {
        failed += 1;
        println("FAIL " + label + " got=" + string(got) + " want=" + string(want));
    }
}

fn main() {
    // ---- core ----
    let a = ll.array(list(list(1, 2), list(3, 4)), null);
    chk("dtype", a.dtype, "int");
    chk("shape", ll.shape_str(a.shape), "(2, 2)");
    chk("get2", ll.get2(a, 1, 0), "3");
    chk("neg index", a.at(list(-1, -1)), "4");
    chk("set2", ll.array(list(list(9, 2), list(3, 4)), null).str(), "[[9, 2]\n [3, 4]]");
    chk("zeros", ll.zeros(list(2, 2)).str(), "[[0.0, 0.0]\n [0.0, 0.0]]");
    chk("eye", ll.eye(2, null).str(), "[[1.0, 0.0]\n [0.0, 1.0]]");
    chk("linspace", ll.linspace(0.0, 1.0, 3, true).str(), "[0.0, 0.5, 1.0]");
    chk("arange", ll.arange(0, 5, 2).str(), "[0, 2, 4]");
    // float-step arange follows numpy: length ceil((stop-start)/step), first
    // two samples start / start+step, then start + i*reconstructed_delta
    chk("arange float len", ll.arange(0.3, 0.9, 0.1).size(), "7");
    close("arange float first", ll.get1(ll.arange(0.3, 0.9, 0.1), 0), 0.3);
    close("arange float last", ll.get1(ll.arange(0.3, 0.9, 0.1), 6), 0.9);
    chk("arange float neg len", ll.arange(1.0, 0.0, -0.3).size(), "4");
    chk("arange float back empty", ll.arange(1.0, 5.0, -0.5).size(), "0");
    chk("arange float eq empty", ll.arange(2.0, 2.0, 0.25).size(), "0");
    chk("arange float mixed", ll.arange(0, 5, 0.5).str(), "[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]");
    chk("linspace noend", ll.linspace(0.0, 10.0, 5, false).str(), "[0.0, 2.0, 4.0, 6.0, 8.0]");
    chk("linspace num1", ll.linspace(3.0, 9.0, 1, true).str(), "[3.0]");
    chk("linspace num1 noend", ll.linspace(3.0, 9.0, 1, false).str(), "[3.0]");
    chk("linspace num0", ll.linspace(0.0, 1.0, 0, true).size(), "0");
    chk("linspace last exact", ll.linspace(0.1, 0.9, 3, true).str(), "[0.1, 0.5, 0.9]");
    chk("reshape", ll.reshape(a, list(4)).str(), "[1, 2, 3, 4]");
    chk("flatten", ll.ravel(a).str(), "[1, 2, 3, 4]");
    chk("transpose", a.transpose().str(), "[[1, 3]\n [2, 4]]");
    chk("to_list", string(a.to_list()), "[[1, 2], [3, 4]]");
    chk("astype", ll.astype(ll.array(list(1.9, 2.1), null), "int").str(), "[1, 2]");
    chk("row", ll.row(a, 1).str(), "[3, 4]");
    chk("col", ll.col(a, -1).str(), "[2, 4]");

    // ---- ops ----
    let x = ll.array(list(1.0, 2.0, 3.0), null);
    let y = ll.array(list(10.0, 20.0, 30.0), null);
    chk("add", ll.add(x, y).str(), "[11.0, 22.0, 33.0]");
    chk("sub", ll.subtract(y, x).str(), "[9.0, 18.0, 27.0]");
    chk("mul", ll.multiply(x, y).str(), "[10.0, 40.0, 90.0]");
    chk("div", ll.divide(y, x).str(), "[10.0, 10.0, 10.0]");
    chk("div0", ll.divide(ll.ones(list(1)), ll.zeros(list(1))).str(), "[inf]");
    chk("scalar", ll.add(x, 1.5).str(), "[2.5, 3.5, 4.5]");
    chk("broadcast", ll.add(ll.zeros(list(2, 2)), ll.array(list(1, 2), null)).str(), "[[1.0, 2.0]\n [1.0, 2.0]]");
    chk("gt", ll.greater(x, 1.5).str(), "[false, true, true]");
    chk("eq", ll.equal(x, ll.array(list(1.0, 9.0, 3.0), null)).str(), "[true, false, true]");
    chk("bool arith", ll.add(ll.array(list(true, false), null), ll.array(list(true, true), null)).str(), "[2, 1]");
    chk("clip", ll.clip(x, 1.5, 2.5).str(), "[1.5, 2.0, 2.5]");
    chk("sqrt", ll.sqrt(ll.array(list(4.0, 9.0), null)).str(), "[2.0, 3.0]");
    chk("exp", ll.exp(ll.zeros(list(1))).str(), "[1.0]");
    chk("nan", ll.isnan(ll.divide(ll.zeros(list(1)), ll.zeros(list(1)))).str(), "[true]");
    chk("pow int", ll.power(ll.array(list(2, 3), null), ll.array(list(3, 2), null)).str(), "[8, 9]");
    chk("map_fn", ll.map_fn(x, fn(v) { return v * 10.0; }).str(), "[10.0, 20.0, 30.0]");
    chk("any/all", string(ll.any(ll.greater(x, 2.0))) + string(ll.all(ll.greater(x, 0.0))), "truetrue");
    chk("3d bcast", ll.shape_str(ll.add(ll.zeros(list(2, 1, 3)), ll.zeros(list(1, 2, 1))).shape), "(2, 2, 3)");
    // round: numpy's banker's rounding (round half to even), both signs.
    let rnd0 = ll.round(ll.array(list(-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5), null), 0);
    close("round tie -3.5", ll.get1(rnd0, 0), -4.0);
    close("round tie -2.5", ll.get1(rnd0, 1), -2.0);
    close("round tie -1.5", ll.get1(rnd0, 2), -2.0);
    close("round tie -0.5", ll.get1(rnd0, 3), 0.0);
    close("round tie 0.5", ll.get1(rnd0, 4), 0.0);
    close("round tie 1.5", ll.get1(rnd0, 5), 2.0);
    close("round tie 2.5", ll.get1(rnd0, 6), 2.0);
    close("round tie 3.5", ll.get1(rnd0, 7), 4.0);
    let rnd2 = ll.round(ll.array(list(0.125, 0.375, -0.125, 2.675, 1.005, 4.285), null), 2);
    close("round dec2 0.125", ll.get1(rnd2, 0), 0.12);
    close("round dec2 0.375", ll.get1(rnd2, 1), 0.38);
    close("round dec2 -0.125", ll.get1(rnd2, 2), -0.12);
    close("round dec2 2.675", ll.get1(rnd2, 3), 2.68);
    close("round dec2 1.005", ll.get1(rnd2, 4), 1.0);
    close("round dec2 4.285", ll.get1(rnd2, 5), 4.28);
    let rndn = ll.round(ll.array(list(15.0, 25.0, 35.0, -15.0, -25.0, -35.0), null), -1);
    close("round negdec 15", ll.get1(rndn, 0), 20.0);
    close("round negdec 25", ll.get1(rndn, 1), 20.0);
    close("round negdec 35", ll.get1(rndn, 2), 40.0);
    close("round negdec -15", ll.get1(rndn, 3), -20.0);
    close("round negdec -25", ll.get1(rndn, 4), -20.0);
    close("round negdec -35", ll.get1(rndn, 5), -40.0);

    // ---- manip ----
    let m6 = ll.arange(0, 6, 1).reshape(list(2, 3));
    chk("taxes", ll.transpose_axes(m6, list(1, 0)).str(), "[[0, 3]\n [1, 4]\n [2, 5]]");
    chk("reshape -1", ll.reshape(m6, list(-1)).str(), "[0, 1, 2, 3, 4, 5]");
    chk("vstack", ll.vstack(list(ll.array(list(1, 2), null), ll.array(list(3, 4), null))).str(), "[[1, 2]\n [3, 4]]");
    chk("hstack", ll.hstack(list(ll.array(list(1, 2), null), ll.array(list(3, 4), null))).str(), "[1, 2, 3, 4]");
    chk("tile", ll.tile(ll.array(list(1, 2), null), list(2)).str(), "[1, 2, 1, 2]");
    chk("flip", ll.flip(ll.array(list(1, 2, 3), null)).str(), "[3, 2, 1]");
    chk("roll", ll.roll(ll.array(list(1, 2, 3, 4), null), 1).str(), "[4, 1, 2, 3]");
    chk("pad", ll.pad(ll.array(list(1, 2, 3), null), 1, 0).str(), "[0, 1, 2, 3, 0]");
    chk("where", ll.where(ll.array(list(true, false), null), ll.array(list(1, 2), null), ll.array(list(10, 20), null)).str(), "[1, 20]");
    chk("take", ll.take(ll.array(list(5, 6, 7), null), ll.array(list(2, 0), null)).str(), "[7, 5]");
    chk("compress", ll.compress(ll.array(list(1, 2, 3), null), ll.array(list(true, false, true), null)).str(), "[1, 3]");
    chk("argsort", ll.argsort(ll.array(list(30.0, 10.0, 20.0), null)).str(), "[1, 2, 0]");
    chk("sort", ll.sort(ll.array(list(3.0, 1.0, 2.0), null)).str(), "[1.0, 2.0, 3.0]");
    chk("unique", ll.unique(ll.array(list(2, 1, 2, 3), null)).unwrap().str(), "[1, 2, 3]");

    // ---- set operations ----
    let set_a = ll.array(list(3, 1, 2, 2, 5), null);
    let set_b = ll.array(list(2, 4, 3, 8), null);
    chk("intersect1d", ll.intersect1d(set_a, set_b, false).str(), "[2, 3]");
    chk("intersect1d au", ll.intersect1d(set_a, set_b, true).str(), "[2, 2, 3]");
    chk("union1d", ll.union1d(set_a, set_b).str(), "[1, 2, 3, 4, 5, 8]");
    chk("setdiff1d", ll.setdiff1d(set_a, set_b, false).str(), "[1, 5]");
    chk("setdiff1d au", ll.setdiff1d(set_a, set_b, true).str(), "[1, 5]");
    chk("setxor1d", ll.setxor1d(set_a, set_b, false).str(), "[1, 4, 5, 8]");
    chk("setxor1d au", ll.setxor1d(set_a, set_b, true).str(), "[1, 4, 5, 8]");
    chk("in1d", ll.in1d(set_a, set_b, false).str(), "[true, false, true, true, false]");
    chk("in1d invert", ll.in1d(set_a, set_b, true).str(), "[false, true, false, false, true]");
    chk("in1d empty b", ll.in1d(set_a, ll.array(list(), null), false).str(), "[false, false, false, false, false]");
    chk("in1d 2d a", ll.in1d(ll.array(list(list(1, 2), list(3, 4)), null), set_b, false).str(), "[false, true, true, true]");
    chk("set ops float dtype", ll.union1d(ll.array(list(1.5), null), ll.array(list(2), null)).dtype, "float");

    // ---- NaN ordering (regression: `unique`/`argsort`/`sort_rows` used to
    // throw on NaN data because the sort comparator fed NaN to `<`; NumPy
    // sorts NaN last and np.unique collapses NaNs into one group) ----
    // The descending case pins landlord's own convention (full mirror of the
    // ascending order) because NumPy defines no descending sort at all.
    let nan_v = nan();
    let nan_arr = ll.array(list(nan_v, nan_v, 1.0, nan_v), null);
    chk("unique nan", ll.unique(nan_arr).unwrap().str(), "[1.0, nan]");
    chk("unique nan count", ll.unique_with_counts(nan_arr).unwrap()["counts"].str(), "[1, 3]");
    chk("sort nan", ll.sort(nan_arr).str(), "[1.0, nan, nan, nan]");
    chk("sort_rows nan", ll.sort_rows(ll.array(list(list(nan_v, 2.0), list(1.0, 1.0), list(nan_v, 0.0)), null), 0).str(), "[[1.0, 1.0]\n [nan, 2.0]\n [nan, 0.0]]");
    chk("argsort nan", ll.argsort(nan_arr).str(), "[2, 0, 1, 3]");
    chk("argsort nan desc", ll.argsort(nan_arr, true).str(), "[0, 1, 3, 2]");
    chk("isin", ll.isin(ll.array(list(1, 5), null), ll.array(list(1), null)).str(), "[true, false]");
    chk("tril", ll.tril(ll.ones(list(2, 2))).str(), "[[1.0, 0.0]\n [1.0, 1.0]]");
    chk("squeeze", ll.squeeze(ll.ones(list(1, 3, 1))).str(), "[1.0, 1.0, 1.0]");
    chk("nonzero", ll.nonzero(ll.array(list(0.0, 4.0, 0.0), null)).str(), "[1]");
    chk("append", ll.append(ll.array(list(1), null), ll.array(list(2, 3), null)).str(), "[1, 2, 3]");

    // ---- linalg ----
    let mm = ll.array(list(list(4.0, 1.0), list(2.0, 3.0)), null);
    close("det", ll.det(mm), 10.0);
    let inv = ll.inv(mm);
    close("inv00", ll.get2(ll.matmul(mm, inv), 0, 0), 1.0);
    close("inv11", ll.get2(ll.matmul(mm, inv), 1, 1), 1.0);
    close("solve0", ll.get1(ll.solve(mm, ll.array(list(1.0, 2.0), null)), 0), 0.1);
    close("solve1", ll.get1(ll.solve(mm, ll.array(list(1.0, 2.0), null)), 1), 0.6);
    close("trace", ll.trace(mm), 7.0);
    close("norm2", ll.norm(ll.array(list(3.0, 4.0), null), null), 5.0);
    // L1.6: numpy ord values and axis reduction.
    let nv = ll.array(list(3.0, -4.0, 0.0, 2.0), null);
    close("norm v0", ll.norm(nv, 0), 3.0);
    close("norm v1", ll.norm(nv, 1), 9.0);
    close("norm v_neg1", ll.norm(nv, -1), 0.0);
    close("norm v_neg2", ll.norm(nv, -2), 0.0);
    close("norm v_inf", ll.norm(nv, "inf"), 4.0);
    close("norm v_neginf", ll.norm(nv, "-inf"), 0.0);
    close("norm v_neg1_nonzero", ll.norm(ll.array(list(1.0, 2.0, 4.0), null), -1), 0.5714285714285714);
    close("norm spectral", ll.norm(mm, 2), 5.116672736016927);
    close("norm smallest", ll.norm(mm, -2), 1.9543950758485482);
    close("norm nuclear", ll.norm(mm, "nuc"), 7.0710678118654755);
    let na = ll.array(list(list(1.0, 2.0, 3.0), list(-4.0, 5.0, -6.0), list(7.0, -8.0, 9.0)), null);
    close("norm fro", ll.norm(na, null), 16.881943016134134);
    close("norm m1", ll.norm(na, 1), 18.0);
    close("norm m_neg1", ll.norm(na, -1), 12.0);
    close("norm m_inf", ll.norm(na, "inf"), 24.0);
    close("norm m_neginf", ll.norm(na, "-inf"), 6.0);
    chk("norm axis shape", ll.shape_str(ll.norm(na, 2, 0).shape), "(3,)");
    close("norm axis0", ll.get1(ll.norm(na, 2, 0), 0), 8.12403840463596);
    close("norm axis1", ll.get1(ll.norm(na, 2, 1), 2), 13.92838827718412);
    close("norm axis0_inf", ll.get1(ll.norm(na, "inf", 0), 2), 9.0);
    close("norm axis1_neg1", ll.get1(ll.norm(na, -1, 1), 0), 0.5454545454545455);
    // L1.4: tensordot with explicit axis pairs (numpy expectations).
    let td_a = ll.arange(0.0, 12.0, 1.0).reshape(list(2, 2, 3));
    let td_b = ll.arange(0.0, 18.0, 1.0).reshape(list(3, 2, 3));
    let td = ll.tensordot(td_a, td_b, list(list(0, 2), list(1, 0)));
    chk("tensordot axes shape", ll.shape_str(td.shape), "(2, 3)");
    close("tensordot axes 00", ll.get2(td, 0, 0), 231.0);
    close("tensordot axes 02", ll.get2(td, 0, 2), 279.0);
    close("tensordot axes 11", ll.get2(td, 1, 1), 408.0);
    let td1 = ll.tensordot(td_a, td_b, list(list(2), list(0)));
    chk("tensordot axes1 shape", ll.shape_str(td1.shape), "(2, 2, 2, 3)");
    close("tensordot axes1 first", ll.get1(ll.ravel(td1), 0), 30.0);
    close("tensordot axes1 last", ll.get1(ll.ravel(td1), 23), 342.0);
    close("tensordot int nd", ll.get1(ll.ravel(ll.tensordot(td_a, td_b, 1)), 0), 30.0);
    close("dot", ll.dot(ll.array(list(1.0, 2.0), null), ll.array(list(3.0, 4.0), null)), 11.0);
    // L1.1: dot dispatches on ndim, delegating the matrix cases to matmul.
    let ldot_v = ll.array(list(1.0, 2.0), null);
    let ldot_m = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    chk("dot 2d2d", ll.dot(ldot_m, ldot_m).str(), "[[ 7.0, 10.0]\n [15.0, 22.0]]");
    chk("dot 2d1d", ll.dot(ldot_m, ldot_v).str(), "[5.0, 11.0]");
    chk("dot 1d2d", ll.dot(ldot_v, ldot_m).str(), "[7.0, 10.0]");
    // legacy flattened scalar form survives under vdot.
    close("vdot legacy", ll.vdot(ldot_m, ldot_m), 30.0);
    chk("cross", ll.cross(ll.array(list(1.0, 0.0, 0.0), null), ll.array(list(0.0, 1.0, 0.0), null)).str(), "[0.0, 0.0, 1.0]");
    let sym = ll.array(list(list(2.0, 1.0), list(1.0, 2.0)), null);
    let ev = ll.eig(sym).unwrap()["values"];
    close("eig0", ll.get1(ev, 0), 1.0);
    close("eig1", ll.get1(ev, 1), 3.0);
    let qrp = ll.matmul(ll.qr(mm).unwrap()["q"], ll.qr(mm).unwrap()["r"]);
    close("qr00", ll.get2(qrp, 0, 0), 4.0);
    close("qr11", ll.get2(qrp, 1, 1), 3.0);
    close("mp", ll.get2(ll.matrix_power(mm, 2), 0, 0), 18.0);
    chk("rank", ll.matrix_rank(ll.array(list(list(1.0, 2.0), list(2.0, 4.0)), null)), "1");
    close("chol", ll.get2(ll.cholesky(ll.array(list(list(4.0, 2.0), list(2.0, 3.0)), null)), 0, 0), 2.0);
    close("cond", ll.cond(sym), 3.0);

    // ---- stats ----
    let d = ll.arange(1.0, 11.0, 1.0);
    close("sum", ll.sum(d, null), 55.0);
    close("mean", ll.mean(d, null), 5.5);
    close("var", ll.var(d, 0), 8.25);
    close("vars", ll.var(d, 1), 9.166666666666666);
    close("median", ll.median(d), 5.5);
    close("q25", ll.percentile(d, 25.0), 3.25);
    // L1.2: q list, interpolation methods, axis, legacy interpolation spelling.
    let pct_q = list(0.0, 25.0, 50.0, 75.0, 100.0);
    chk("pct list", ll.percentile(d, pct_q).str(), "[1.0, 3.25, 5.5, 7.75, 10.0]");
    chk("pct lower", ll.percentile(d, pct_q, null, "lower").str(), "[1.0, 3.0, 5.0, 7.0, 10.0]");
    chk("pct higher", ll.percentile(d, pct_q, null, "higher").str(), "[1.0, 4.0, 6.0, 8.0, 10.0]");
    chk("pct midpoint", ll.percentile(d, pct_q, null, "midpoint").str(), "[1.0, 3.5, 5.5, 7.5, 10.0]");
    chk("pct nearest", ll.percentile(d, pct_q, null, "nearest").str(), "[1.0, 3.0, 5.0, 8.0, 10.0]");
    chk("pct interpolation alias", ll.percentile(d, pct_q, null, "linear", "lower").str(),
        "[1.0, 3.0, 5.0, 7.0, 10.0]");
    let pct_m = ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null);
    chk("pct axis0", ll.percentile(pct_m, 50.0, 0).str(), "[2.5, 3.5, 4.5]");
    chk("pct axis1", ll.percentile(pct_m, 25.0, 1).str(), "[1.5, 4.5]");
    chk("pct axis q", ll.percentile(pct_m, list(25.0, 75.0), 0).str(),
        "[[1.75, 2.75, 3.75]\n [3.25, 4.25, 5.25]]");
    close("std", ll.std(d, 1), 3.0276503540974917);
    chk("mode", ll.mode(ll.array(list(3, 1, 3, 2), null)).unwrap(), "3");
    let x2 = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null);
    let y2 = ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null);
    close("corr", ll.corrcoef(x2, y2).at(list(0, 1)), 1.0);
    close("cov", ll.cov(x2, y2).at(list(0, 1)), 5.0);
    // L1.3: matrix outputs, rowvar / bias / ddof and weights.
    close("cov scalar", ll.cov(x2), 2.5);
    close("cov bias", ll.cov(x2, null, true, true), 2.0);
    close("cov 00", ll.cov(x2, y2).at(list(0, 0)), 2.5);
    close("cov 11", ll.cov(x2, y2).at(list(1, 1)), 10.0);
    chk("cov mat shape", ll.shape_str(ll.cov(x2, y2).shape), "(2, 2)");
    close("corr 00", ll.corrcoef(x2, y2).at(list(0, 0)), 1.0);
    chk("corr mat shape", ll.shape_str(ll.corrcoef(x2, y2).shape), "(2, 2)");
    close("cov rowvar false", ll.cov(pct_m, null, false).at(list(0, 0)), 4.5);
    close("cov fw", ll.cov(x2, y2, true, false, null, ll.array(list(1, 3, 2, 4, 1), null)).at(list(0, 1)), 2.9818181818181824);
    chk("cumsum", ll.cumsum(ll.array(list(1.0, 2.0, 3.0), null)).str(), "[1.0, 3.0, 6.0]");
    chk("diff", ll.diff(ll.array(list(1.0, 4.0, 9.0), null)).str(), "[3.0, 5.0]");
    chk("bincount", ll.bincount(ll.array(list(0, 1, 1), null), 0).str(), "[1, 2]");
    chk("hist", ll.hist(ll.array(list(0.5, 1.5, 2.5, 3.5), null), 2).unwrap()["counts"].str(), "[2, 2]");
    chk("colmean", ll.mean(ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null), 0).str(), "[2.0, 3.0]");
    close("zscore mean 0", ll.mean(ll.zscore(d), null), 0.0);
    close("moving", ll.get1(ll.moving_average(ll.array(list(1.0, 2.0, 3.0), null), 3), 0), 2.0);
    close("grad", ll.get1(ll.gradient(ll.array(list(0.0, 2.0, 4.0), null)), 1), 2.0);

    // ---- rand (xorshift128 is engine-identical) ----
    rnd.set_seed(42);
    chk("rand sequence", string(rnd.rand()), "0.2655770778656006");
    chk("rand next", string(rnd.rand()), "0.41437679529190063");
    rnd.set_seed(7);
    chk("randint", rnd.randint(0, 9), "3");
    chk("permutation", rnd.permutation(6).str(), "[0, 4, 1, 3, 2, 5]");
    chk("choice", rnd.choice(ll.array(list(10, 20, 30, 40), null), 3, false).str(), "[20, 10, 30]");
    let xs = list(1, 2, 3);
    rnd.shuffle(xs);
    chk("shuffle", string(xs), "[3, 1, 2]");
    let st = rnd.get_state();
    let sa = rnd.rand();
    rnd.set_state(st);
    chk("state", string(rnd.rand()), string(sa));

    // ---- numerics ----
    chk("fft delta", ll.fft_mag(ll.fft(ll.array(list(1.0, 0.0, 0.0, 0.0), null))).str(), "[1.0, 1.0, 1.0, 1.0]");
    let sig = list();
    let i = 0;
    while i < 16 {
        sig.push(sin(6.283185307179586 * 2.0 * float(i) / 16.0));
        i += 1;
    }
    let arr = ll.array(sig, null);
    chk("fft peak", ll.argmax(ll.fft_mag(ll.fft(arr))), "2");
    let back = ll.ifft(ll.fft(arr));
    let re = list();
    i = 0;
    while i < 16 {
        re.push(back.data[i * 2]);
        i += 1;
    }
    chk("fft roundtrip", ll.allclose(arr, ll.array(re, null)), "true");
    close("trapz", ll.trapz(ll.sin(ll.linspace(0.0, ll.PI, 2001, true)), ll.linspace(0.0, ll.PI, 2001, true)), 2.0);
    close("bisect", num.bisect(fn(v) { return v * v - 4.0; }, 0.0, 5.0), 2.0);
    close("newton", num.newton(fn(v) { return v * v - 2.0; }, 1.0), 1.4142135623730951);
    close("rk4", num.rk4(fn(t, y) { return y; }, 0.0, 1.0, 1.0, 200).unwrap()["y"].data[200], 2.718281828459045);
    chk("interp", ll.interp(ll.array(list(1.5, -1.0), null), ll.array(list(0.0, 1.0, 2.0), null), ll.array(list(0.0, 10.0, 20.0), null)).str(), "[15.0, 0.0]");
    chk("polyval", ll.polyval(ll.array(list(1.0, -3.0, 2.0), null), 3.0), "2.0");
    chk("polyder", ll.polyder(ll.array(list(1.0, -3.0, 2.0), null)).str(), "[2.0, -3.0]");
    chk("polyroots", ll.polyroots(ll.array(list(1.0, -3.0, 2.0), null)).str(), "[2.0, 1.0]");
    chk("polyfit", ll.polyfit(ll.array(list(0.0, 1.0, 2.0), null), ll.array(list(1.0, 3.0, 5.0), null), 1).str(), "[2.0, 1.0]");
    chk("convolve", ll.convolve_fft(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 1.0), null)).str(), "[1.0, 3.0, 5.0, 3.0]");
    chk("next_pow2", num.next_pow2(100), "128");
    chk("isclose", string(num.isclose(1.0, 1.0000001)) + string(num.isclose(1.0, 1.5)), "truefalse");
    chk("allclose", ll.allclose(ll.ones(list(3)), ll.ones(list(3))), "true");

    // ---- format ----
    chk("fmt_float", ll.fmt_float(2.5, 2), "2.50");
    chk("fmt round", ll.fmt_float(0.99995, 3), "1.000");
    chk("fmt neg", ll.fmt_float(-0.5, 1), "-0.5");
    chk("g6", ll.g6(3.0), "3.0");
    chk("fmt_val", ll.fmt_val(42), "42");
    chk("pad", "[" + ll.pad_l("7", 3) + "]", "[  7]");

    // ---- dataframe ----
    let df = ll.dataframe(map(
        "name", list("alice", "bob", "carol"),
        "age", list(30, 25, 41),
        "score", list(91.5, 88.0, 77.25)
    ));
    chk("df shape", string(df.shape()), "[3, 3]");
    chk("df mean", string(df.col("age").mean()), "32.0");
    chk("df at", df.at(1, "name"), "bob");
    chk("df sort", df.sort_values("age", true).at(0, "name"), "carol");
    chk("df filter", df.filter_rows(fn(r) { return r["age"] > 26; }).row_count(), "2");
    chk("df groupby", df.groupby("age", map("n", fn(rows) { return len(rows); })).row_count(), "3");
    let d2 = ll.dataframe(map("name", list("alice", "erin"), "dept", list("eng", "hr")));
    chk("df join", df.join(d2, "name", "left").row_count(), "3");
    chk("df inner", df.join(d2, "name", "inner").row_count(), "1");
    chk("df concat", df.concat_rows(df.head(1)).row_count(), "4");
    chk("df select", df.select_cols(list("name")).col_count(), "1");
    let dnull = ll.dataframe(map("x", list(1.0, null, 3.0)));
    chk("df dropna", dnull.drop_na(null).row_count(), "2");
    chk("df fillna", dnull.fill_na(0, null).col("x").to_list(), "[1.0, 0, 3.0]");
    chk("df isna", dnull.is_na().col("x").to_list(), "[false, true, false]");
    chk("series sort", ll.series("v", list(5, 3, 9)).sorted_by_value(false).to_list(), "[3, 5, 9]");
    chk("series map", ll.series("v", list(5, 3, 9)).map(fn(v) { return v * 2; }).to_list(), "[10, 6, 18]");
    chk("series uniq", ll.series("v", list(1, 1, 2)).unique(), "[1, 2]");
    chk("json", ll.json_stringify(map("a", list(1, 2.5, "x", true, null))), "{\"a\":[1,2.5,\"x\",true,null]}");

    // ---- axis-aware ordering & padding ----
    let am = ll.array(list(list(3.0, 1.0), list(2.0, 4.0)), null);
    chk("sort axis0", string(ll.sort(am, false, 0).to_list()), "[[2.0, 1.0], [3.0, 4.0]]");
    chk("sort axis1", string(ll.sort(am, false, 1).to_list()), "[[1.0, 3.0], [2.0, 4.0]]");
    chk("argsort axis0", string(ll.argsort(am, false, 0).to_list()), "[[1, 0], [0, 1]]");
    chk("take axis1", string(ll.take(am, list(1, 0), 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    chk("compress axis1", string(ll.compress(am, ll.array(list(true, false), null), 1).to_list()), "[[3.0], [2.0]]");
    let adup = ll.array(list(list(1.0, 2.0), list(3.0, 4.0), list(1.0, 2.0)), null);
    chk("unique axis0", string(ll.unique(adup, 0).unwrap().to_list()), "[[1.0, 2.0], [3.0, 4.0]]");
    let apad = ll.array(list(1.0, 2.0, 3.0), null);
    chk("pad reflect", ll.pad(apad, 2, 0.0, "reflect").str(), "[3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]");
    chk("pad symmetric", ll.pad(apad, 2, 0.0, "symmetric").str(), "[2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 2.0]");
    chk("pad wrap", ll.pad(apad, 2, 0.0, "wrap").str(), "[2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0]");
    chk("flip axis1", string(ll.flip(am, 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    chk("roll axis1", string(ll.roll(am, 1, 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    chk("diff axis1", string(ll.diff(am, 1, 1).to_list()), "[[-2.0], [2.0]]");
    let arows = ll.apply_along_axis(am, fn(r) {
        let acc = 0.0;
        let i = 0;
        while i < len(r) {
            acc += r[i];
            i += 1;
        }
        return acc;
    }, 1);
    chk("apply_along_axis", arows.str(), "[4.0, 6.0]");

    // ---- advanced indexing ----
    let cube = ll.arange(0.0, 24.0, 1.0).reshape(list(2, 3, 4));
    chk("slice rows", string(ll.slice(cube, list(0, list(0, 2), null)).to_list()), "[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]");
    chk("slice reversed", ll.slice(cube, list(0, 1, list(null, null, -1))).str(), "[7.0, 6.0, 5.0, 4.0]");
    chk("slice empty", ll.slice(cube, list(0, list(9, 9), null)).str(), "[]");
    chk("take_axis", string(ll.take_axis(cube, list(1, 0), 0).to_list()).slice(0, 7), "[[[12.0");
    chk("boolean_index", ll.boolean_index(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(true, false, true), null)).str(), "[1.0, 3.0]");
    chk("masked_fill", ll.masked_fill(ll.array(list(1.0, 2.0), null), ll.array(list(true, false), null), 0.0).str(), "[0.0, 2.0]");
    chk("diagonal k1", ll.diagonal(ll.arange(0.0, 9.0, 1.0).reshape(list(3, 3)), 1).str(), "[1.0, 5.0]");
    chk("broadcast_to", string(ll.broadcast_to(ll.array(list(7.0), null), list(2, 2)).to_list()), "[[7.0, 7.0], [7.0, 7.0]]");
    chk("unravel", string(ll.unravel_index(7, list(2, 4))), "[1, 3]");
    chk("at_least_1d", ll.at_least_1d(ll.array(list(5), null)).str(), "[5]");

    // ---- N-D reductions ----
    close("sum axis2", ll.get2(ll.sum(cube, 2), 1, 0), 54.0);
    close("1d axis scalar", ll.sum(ll.array(list(1.0, 2.0, 3.0), null), 0), 6.0);
    chk("sum keepdims", ll.shape_str(ll.sum(cube, 1, true).shape), "(2, 1, 4)");
    close("mean axis0", ll.get2(ll.mean(cube, 0), 0, 0), 6.0);
    chk("argmax axis2", string(ll.argmax(cube, 2).to_list()), "[[3, 3, 3], [3, 3, 3]]");
    close("std axis1", ll.get2(ll.std(cube, 0, 1), 0, 0), 3.265986323710904);
    chk("median axis1", string(ll.median(cube, 1).to_list()), "[[4.0, 5.0, 6.0, 7.0], [16.0, 17.0, 18.0, 19.0]]");
    chk("cumsum axis2", string(ll.cumsum(cube, 2).to_list()).slice(0, 22), "[[[0.0, 1.0, 3.0, 6.0]");
    chk("any_axis", string(ll.any_axis(ll.array(list(list(false, true), list(false, false)), null), 0).to_list()), "[false, true]");
    chk("all_axis", string(ll.all_axis(ll.array(list(list(true, true), list(false, true)), null), 1).to_list()), "[true, false]");

    // ---- signal ----
    chk("conv full", ll.convolution(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 1.0), null), null).str(), "[1.0, 3.0, 5.0, 3.0]");
    chk("conv valid", ll.convolution(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 1.0), null), "valid").str(), "[3.0, 5.0]");
    chk("correlate", ll.correlate(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 2.0), null), "valid").str(), "[5.0, 8.0]");
    chk("hann", ll.hann(5).str(), "[0.0, 0.5, 1.0, 0.5, 0.0]");
    chk("hamming", ll.hamming(3).str(), "[0.08, 1.0, 0.08]");
    close("bessel_i0", ll.bessel_i0(2.0), 2.2795853023360673);
    chk("moving_median", ll.moving_median(ll.array(list(3.0, 9.0, 1.0), null), 3).str(), "[3.0, 3.0, 5.0]");
    chk("detrend", ll.detrend(ll.array(list(2.0, 4.0, 6.0), null)).str(), "[0.0, 0.0, 0.0]");
    chk("peaks", ll.find_peaks(ll.array(list(1.0, 3.0, 1.0, 5.0, 2.0), null), null, 1).unwrap()["indices"].str(), "[1, 3]");
    chk("zero_crossings", ll.zero_crossings(ll.array(list(-1.0, 1.0, -1.0), null)), "2");
    chk("resample", ll.resample_linear(ll.array(list(0.0, 4.0), null), 5).str(), "[0.0, 1.0, 2.0, 3.0, 4.0]");
    chk("fft_freq", ll.fft_freq(4, 2.0).str(), "[0.0, 0.125, -0.25, -0.125]");
    close("rms", ll.rms(ll.array(list(1.0, 1.0, 1.0, 1.0), null)), 1.0);

    // ---- optimization ----
    let gs = ll.golden_section(fn(v) { return (v - 1.0) * (v - 1.0); }, 0.0, 3.0, 1.0e-10, 200).unwrap();
    close("golden_section", gs["x"][0], 1.0);
    let quad = fn(v) { return (v[0] - 2.0) * (v[0] - 2.0) + (v[1] - 5.0) * (v[1] - 5.0); };
    let nmr = ll.nelder_mead(quad, list(0.0, 0.0), 1.0e-10, 1000).unwrap();
    close("nelder_mead x", nmr["x"][0], 2.0);
    close("nelder_mead y", nmr["x"][1], 5.0);
    let quadg = fn(v) { return list(2.0 * (v[0] - 2.0), 2.0 * (v[1] - 5.0)); };
    let gdr = ll.gradient_descent(quad, quadg, list(0.0, 0.0), 0.1, 3000, 1.0e-10, 0.0).unwrap();
    close("gradient_descent", gdr["x"][0], 2.0);
    let adm = ll.adam(quad, quadg, list(0.0, 0.0), 0.1, 3000, 1.0e-10).unwrap();
    close("adam", adm["x"][1], 5.0);
    chk("numerical_gradient", ll.numerical_gradient(quad, list(0.0, 0.0), 1.0e-5).str(), "[-4.0, -10.0]");

    // ---- linalg advanced ----
    let lum = ll.lu(ll.array(list(list(4.0, 3.0), list(6.0, 3.0)), null)).unwrap();
    close("lu sign", lum["sign"], -1.0);
    let svdres = ll.svd(ll.array(list(list(1.0, 0.0), list(0.0, 1.0)), null)).unwrap();
    chk("svd identity", svdres["s"].str(), "[1.0, 1.0]");
    let pv = ll.pinv(ll.array(list(list(2.0, 0.0), list(0.0, 4.0)), null));
    close("pinv 0,0", ll.get2(pv, 0, 0), 0.5);
    let lsq = ll.lstsq(ll.vander(ll.array(list(0.0, 1.0, 2.0), null), 2), ll.array(list(1.0, 3.0, 5.0), null)).unwrap();
    close("lstsq slope", lsq["x"].data[0], 2.0);
    close("solve_triangular", ll.get1(ll.solve_triangular(ll.array(list(list(3.0, 0.0), list(0.0, 2.0)), null), ll.array(list(6.0, 4.0), null), true), 0), 2.0);
    close("hilbert 0,0", ll.get2(ll.hilbert(4), 0, 0), 1.0);
    chk("vander shape", ll.shape_str(ll.vander(ll.array(list(1.0, 2.0, 3.0), null), 2).shape), "(3, 2)");

    // ---- dataframe advanced ----
    let wdf = ll.dataframe(map(
        "g", list("a", "a", "b"),
        "k", list("x", "y", "x"),
        "v", list(1.0, 2.0, 3.0)
    ));
    let pv2 = wdf.pivot_table("g", "k", "v", "sum");
    chk("pivot shape", string(pv2.shape()), "[2, 3]");
    close("pivot value", pv2.at(0, "x"), 1.0);
    chk("pivot null", string(pv2.at(1, "y")), "null");
    chk("drop_duplicates", wdf.drop_duplicates(list("g")).row_count(), "2");
    chk("nlargest", wdf.nlargest("v", 1).at(0, "g"), "b");
    chk("rolling", string(wdf.rolling("v", 2, "sum").to_list()), "[null, 3.0, 5.0]");
    chk("rank", string(ll.series("v", list(3, 1, 1)).rank(false).to_list()), "[3.0, 1.5, 1.5]");
    let side = ll.dataframe(map("k", list("x"), "tag", list("T")));
    chk("merge rows", wdf.merge(side, "k", "left").row_count(), "3");
    chk("merge inner", wdf.merge(side, "k", "inner").row_count(), "2");
    chk("markdown", wdf.head(1).to_markdown().slice(0, 5), "| g |");
    close("corr self", wdf.corr().at(0, "v"), 1.0);

    // ---- distributions ----
    close("norm_cdf(0)", ll.norm_cdf(0.0), 0.5);
    close("norm_cdf(1.96)", ll.norm_cdf(1.959963985), 0.975);
    close("norm_ppf(.975)", ll.norm_ppf(0.975), 1.9599639845400545);
    close("erf(1)", ll.erf(1.0), 0.8427007929497149);
    close("lgamma(.5)", ll.lgamma(0.5), 0.5723649429247001);
    close("betai", ll.betai(2.0, 3.0, 0.5), 0.6875);
    close("gammainc", ll.gammainc(2.0, 2.0), 0.5939941502901618);
    close("t_cdf", ll.t_cdf(2.228138852, 10.0), 0.975);
    close("t_ppf", ll.t_ppf(0.975, 10.0), 2.228138852);
    close("chi2_cdf", ll.chi2_cdf(5.991464547, 2.0), 0.95);
    close("f_cdf", ll.f_cdf(4.102821, 2.0, 10.0), 0.95);
    close("p_t", ll.p_t(2.228138852, 10.0), 0.05);
    close("binom_cdf", ll.binom_cdf(3, 10, 0.5), 0.171875);
    close("poisson_cdf", ll.poisson_cdf(3, 2.0), 0.8571234605);

    // ---- inference & missing data ----
    let samp = ll.array(list(12.0, 15.0, 9.0, 18.0, 11.0, 14.0, 10.0, 16.0), null);
    close("sem", ll.sem(samp), 1.1090133968017313);
    let ci = ll.mean_ci(samp, 0.95).unwrap();
    close("ci lo", ci["lo"], 10.502600026581332);
    close("ci hi", ci["hi"], 15.747399973418668);
    let t1 = ll.t_test_1samp(samp, 12.0).unwrap();
    close("t_test p", t1["p"], 0.3441572202882883);
    let samp2 = ll.array(list(10.0, 8.0, 12.0, 9.0, 11.0, 7.0), null);
    let t2 = ll.t_test_ind(samp, samp2).unwrap();
    close("welch df", t2["df"], 11.57072725711073);
    let chi = ll.chi2_contingency(ll.array(list(list(20.0, 10.0), list(10.0, 20.0)), null)).unwrap();
    close("chi2", chi["chi2"], 6.666666666666667);
    let nanv = ll.array(list(1.0, nan(), 3.0), null);
    close("nansum", ll.nansum(nanv, null), 4.0);
    close("nanmean", ll.nanmean(nanv, null), 2.0);
    close("nanstd", ll.nanstd(nanv, 1, null), 1.4142135623730951);
    chk("count_valid", ll.count_valid(nanv, null), "2");
    close("nanpercentile", ll.nanpercentile(nanv, 50.0), 2.0);

    // ---- ml ----
    let Xds = ll.array(list(list(1.0, 0.0), list(2.0, 1.0), list(3.0, 0.5), list(4.0, 2.0), list(5.0, 1.5), list(6.0, 0.0)), null);
    let yds = ll.array(list(5.0, 6.0, 8.5, 9.0, 11.5, 15.0), null);
    let model = ll.ols(Xds, yds, true).unwrap();
    close("ols intercept", model["intercept"], 3.0);
    close("ols coef1", ll.get1(model["coef"], 1), -1.0);
    close("ols r2", model["r2"], 1.0);
    let sp = ll.train_test_split(Xds, yds, 0.33, 7, true).unwrap();
    chk("split rows", string(sp["X_train"].shape[0]) + "/" + string(sp["X_test"].shape[0]), "4/2");
    let scal = ll.standardize(Xds).unwrap();
    close("std mean", ll.get1(ll.mean(scal["X"], 0), 0), 0.0);
    let pca_res = ll.pca(Xds, 1).unwrap();
    chk("pca shape", ll.shape_str(pca_res["transformed"].shape), "(6, 1)");
    let blobs = ll.array(list(list(0.0, 0.0), list(0.1, 0.2), list(5.0, 5.0), list(5.1, 4.9), list(10.0, 0.0), list(9.9, 0.1)), null);
    let km = ll.kmeans(blobs, 3, 100, 3, 1.0e-8).unwrap();
    chk("kmeans clusters", string(km["labels"].data[0] != km["labels"].data[2]) + string(km["labels"].data[2] != km["labels"].data[4]), "truetrue");
    close("mse", ll.mse(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 2.0, 4.0), null)), 0.3333333333333333);
    chk("confusion", string(ll.confusion_matrix(ll.array(list(0, 1, 1), null), ll.array(list(0, 1, 0), null), 2).unwrap().to_list()), "[[1, 0], [1, 1]]");
    chk("one_hot", string(ll.one_hot(ll.array(list(0, 1), null), 2).unwrap().to_list()), "[[1.0, 0.0], [0.0, 1.0]]");
    close("sigmoid", ll.get1(ll.sigmoid(ll.array(list(0.0), null)), 0), 0.5);

    // ---- dataframe additions ----
    let dts = ll.dataframe(map("v", list(10.0, 12.0, 9.0), "k", list("a", "a", "b")));
    chk("describe labels", dts.describe().at(0, "statistic"), "count");
    chk("describe rows", dts.describe().row_count(), "8");
    chk("shift", string(dts.shift("v", 1).to_list()), "[null, 10.0, 12.0]");
    close("pct_change", dts.pct_change("v", 1).get(2), -0.25);
    chk("groupby_multi", dts.groupby_multi(list("k"), map("n", fn(r) { return len(r); })).row_count(), "2");
    chk("sort_by", dts.sort_by(list("k", "v"), false).at(0, "v"), "10.0");
    chk("cut", string(dts.cut("v", 2).to_list()), "[0, 1, 0]");
    chk("sample", dts.sample(2, 5, false).unwrap().row_count(), "2");

    // ---- csv options & round-trip ----
    let cdf = ll.dataframe(map("a", list("x,y", "say \"hi\""), "b", list(1.5, null)));
    cdf.to_csv("selftest_tmp.csv", true);
    let crb = ll.read_csv_df("selftest_tmp.csv").unwrap();
    chk("csv quoted", crb.at(0, "a"), "x,y");
    chk("csv escaped", crb.at(1, "a"), "say \"hi\"");
    chk("csv index col", crb.has_col("index"), "true");
    chk("csv null", string(crb.at(1, "b")), "null");
    chk("csv nrows", ll.read_csv_df("selftest_tmp.csv", ",", true, null, null, 0, 1).unwrap().row_count(), "1");
    chk("csv dtype", type_of(ll.read_csv_df("selftest_tmp.csv", ",", true, "string").unwrap().at(0, "b")), "string");
    chk("csv na_values", string(ll.read_csv_df("selftest_tmp.csv", ",", true, null, list("x,y")).unwrap().at(0, "a")), "null");

    // ---- reshape ----
    let rw = ll.dataframe(map("city", list("x", "y"), "jan", list(1.0, 2.0), "feb", list(3.0, 4.0)));
    let rl = rw.melt(list("city"));
    chk("melt shape", string(rl.shape()), "[4, 3]");
    chk("melt roundtrip", string(rl.unstack("city", "variable", "value").unwrap().row_values()), "[[x, 1.0, 3.0], [y, 2.0, 4.0]]");
    chk("stack rows", rw.stack().row_count(), "6");
    chk("stack roundtrip", string(rw.stack().unstack("index", "variable", "value").unwrap().row_values()), "[[0, x, 1.0, 3.0], [1, y, 2.0, 4.0]]");
    let sr2 = ll.series("v", list(1.0, 2.0, 3.0, 4.0, null));
    chk("rolling min_periods", string(sr2.rolling(3, "mean", 1).to_list()), "[1.0, 1.5, 2.0, 3.0, 3.5]");
    close("expanding", sr2.expanding("mean", 1).get(3), 2.5);
    let ml2 = ll.dataframe(map("id", list(1, 2), "v", list(10.0, 20.0)));
    let mr2 = ll.dataframe(map("key", list(1, 3), "v", list(100.0, 300.0)));
    chk("merge indicator", string(ml2.merge(mr2, null, "outer", "id", "key", null, true).col("_merge").to_list()), "[both, left_only, right_only]");
    let dd2 = ll.dataframe(map("k", list("a", "b", "a")));
    chk("duplicated", string(dd2.duplicated(list("k")).to_list()), "[false, false, true]");
    chk("factorize", string(dd2.factorize("k").unwrap()["codes"].to_list()), "[0, 1, 0]");
    let ia2 = ll.dataframe(map("r", list("r1", "r2"), "x", list(1.0, 2.0))).set_index("r");
    let ib2 = ll.dataframe(map("r", list("r2", "r3"), "y", list(30.0, 20.0))).set_index("r");
    chk("concat_cols", string(ia2.concat_cols(ib2).row_values()), "[[1.0, null], [2.0, 30.0], [null, 20.0]]");
    chk("reset_index", string(ia2.reset_index().col_names), "[index, x]");
    chk("text upper", string(ll.series("n", list("ab", null)).text().upper().to_list()), "[AB, null]");
    let sel2 = ll.array(list(1.0, 5.0, 9.0), null);
    chk("select", string(ll.select(list(ll.less(sel2, 3.0), ll.greater(sel2, 7.0)), list(ll.full(list(3), -1.0), ll.full(list(3), 1.0)), 0.0).to_list()), "[-1.0, 0.0, 1.0]");
    chk("histogram2d", string(ll.histogram2d(ll.array(list(0.0, 1.0), null), ll.array(list(0.0, 1.0), null), 2).unwrap()["counts"].to_list()), "[[1, 0], [0, 1]]");
    chk("result_type", ll.result_type(ll.array(list(1, 2), null), ll.array(list(1.0), null)), "float64");
    rnd.set_seed(3);
    chk("beta in range", string(ll.beta_sample(2.0, 5.0) >= 0.0), "true");
    let bm2 = ll.ones(list(2, 2, 2));
    chk("batched matmul", ll.shape_str(ll.matmul(bm2, bm2).shape), "(2, 2, 2)");
    chk("einsum", string(ll.einsum("ij->ji", list(ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null))).to_list()), "[[1.0, 3.0], [2.0, 4.0]]");
    // L1.5: n operands, ellipsis, implicit output and the optimize= flag.
    let es_p = ll.arange(0.0, 4.0, 1.0).reshape(list(2, 2));
    let es3 = ll.einsum("ij,jk,kl->il", list(es_p, es_p, ll.eye(2, null)));
    chk("einsum 3ops shape", ll.shape_str(es3.shape), "(2, 2)");
    close("einsum 3ops 00", ll.get2(es3, 0, 0), 2.0);
    close("einsum 3ops 11", ll.get2(es3, 1, 1), 11.0);
    let es_a = ll.arange(0.0, 12.0, 1.0).reshape(list(2, 2, 3));
    let es_b = ll.arange(0.0, 9.0, 1.0).reshape(list(3, 3));
    let es_e = ll.einsum("i...j,jk->i...k", list(es_a, es_b), true);
    chk("einsum ellipsis shape", ll.shape_str(es_e.shape), "(2, 2, 3)");
    close("einsum ellipsis 000", ll.get1(ll.ravel(es_e), 0), 15.0);
    close("einsum ellipsis last", ll.get1(ll.ravel(es_e), 11), 156.0);
    let es_i = ll.einsum("ij...", list(es_a));
    chk("einsum implicit shape", ll.shape_str(es_i.shape), "(3, 2, 2)");
    close("einsum implicit first", ll.get1(ll.ravel(es_i), 0), 0.0);
    close("einsum implicit fourth", ll.get1(ll.ravel(es_i), 3), 9.0);
    let es_v = ll.array(list(1.0, 2.0, 3.0), null);
    close("einsum optimize ignored", ll.einsum("i,i->", list(es_v, es_v), true), 14.0);
    let fx2 = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), null);
    close("fft any len", ll.get2(ll.fft_any_len(fx2), 0, 0), 21.0);
    close("fft bin1", ll.get2(ll.fft_any_len(fx2), 1, 1), 5.196152422706632);

    // ---- fft sign convention (regression: fft_core used to conjugate) ----
    // For a real input X[n-k] = conj(X[k]), so a conjugated transform shows up
    // as a flipped imaginary part at bin 1. These four values pin the sign.
    let f4 = ll.fft(ll.array(list(1.0, 2.0, 3.0, 4.0), null));
    close("fft4 re1", ll.get2(f4, 1, 0), -2.0);
    close("fft4 im1", ll.get2(f4, 1, 1), 2.0);
    close("fft4 re3", ll.get2(f4, 3, 0), -2.0);
    close("fft4 im3", ll.get2(f4, 3, 1), -2.0);
    let f8 = ll.fft(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), null));
    close("fft8 im1", ll.get2(f8, 1, 1), 9.65685424949238);
    close("fft8 im7", ll.get2(f8, 7, 1), -9.65685424949238);
    // round trip through every inverse
    let rt4 = ll.array(list(1.0, 2.0, 3.0, 4.0), null);
    close("ifft(fft)", ll.get2(ll.ifft(ll.fft(rt4)), 2, 0), 3.0);
    close("irfft(rfft)", ll.irfft(ll.rfft(rt4)).data[2], 3.0);
    let g2 = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    close("fft2 re1", ll.fft2(g2).data[4], -4.0);
    close("ifft2(fft2)", ll.ifft2(ll.fft2(g2)).data[4], 3.0);
    close("irfft2(rfft2)", ll.irfft2(ll.rfft2(g2)).data[1], 2.0);

    // ---- distributions (pdf/pmf/quantile) ----
    close("t_pdf", ll.t_pdf(0.0, 10.0), 0.3891084);
    close("f_pdf", ll.f_pdf(1.0, 2.0, 10.0), 0.3348979767);
    close("beta_pdf", ll.beta_pdf(0.5, 2.0, 3.0), 1.5);
    close("gamma_cdf", ll.gamma_cdf(2.0, 2.0, 1.0), 0.5939942);
    close("lognorm_cdf", ll.lognorm_cdf(1.0, 0.0, 1.0), 0.5);
    close("weibull_cdf", ll.weibull_cdf(1.0, 1.0, 1.0), 0.6321206);
    close("binom_pmf", ll.binom_pmf(3, 10, 0.5), 0.1171875);
    close("poisson_pmf", ll.poisson_pmf(3, 2.0), 0.1804470);
    close("hypergeom_pmf", ll.hypergeom_pmf(1, 10, 4, 3), 0.5);
    close("f_ppf", ll.f_ppf(0.95, 2.0, 10.0), 4.102821);
    close("gamma_ppf", ll.gamma_ppf(0.5, 2.0, 1.0), 1.678347);
    chk("choose", ll.choose(10, 3), "120.0");

    // ---- robust descriptives ----
    let rd = ll.array(list(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0), null);
    close("geometric_mean", ll.geometric_mean(rd), 4.6032156);
    close("harmonic_mean", ll.harmonic_mean(rd), 4.2017507);
    close("trimmed_mean", ll.trimmed_mean(rd, 0.25), 4.5);
    close("winsorized_mean", ll.winsorized_mean(rd, 0.25), 4.625);
    close("mad", ll.mad(rd), 0.5);
    close("iqr", ll.iqr(rd), 1.5);
    close("cv", ll.cv(rd), 0.4276180);
    close("skewness_corrected", ll.skewness_corrected(rd), 0.8184876);
    close("kurtosis_corrected", ll.kurtosis_corrected(rd), 0.940625);
    close("entropy", ll.entropy(rd, null), 1.4941751);
    chk("rankdata", string(ll.rankdata(rd).to_list()), "[1.0, 3.0, 3.0, 3.0, 5.5, 5.5, 7.0, 8.0]");
    close("percentile_rank", ll.percentile_rank(rd, 5.0), 62.5);

    // ---- hypothesis tests ----
    let h1 = ll.array(list(1.0, 2.0, 3.0), null);
    let h2 = ll.array(list(4.0, 5.0, 6.0), null);
    let h3 = ll.array(list(7.0, 8.0, 9.0), null);
    let av = ll.anova_oneway(list(h1, h2, h3)).unwrap();
    close("anova F", av["f"], 27.0);
    close("anova p", av["p"], 0.001);
    close("anova eta2", av["eta_sq"], 0.9);
    let mw = ll.mann_whitney_u(h1, h3).unwrap();
    close("mann_whitney p", mw["p"], 0.1);
    chk("mann_whitney method", mw["method"], "exact");
    let kw = ll.kruskal_wallis(list(h1, h2, h3)).unwrap();
    close("kruskal h", kw["h"], 7.2);
    let fe = ll.fisher_exact(3, 1, 1, 3).unwrap();
    close("fisher p", fe["p"], 0.4857142857);
    let gof = ll.chi2_gof(ll.array(list(10.0, 20.0, 30.0, 40.0), null), null).unwrap();
    close("chi2_gof", gof["chi2"], 20.0);
    let mc = ll.mcnemar_test(10, 2, false).unwrap();
    close("mcnemar", mc["chi2"], 4.0833333);
    let pr1 = ll.prop_test_1samp(60, 100, 0.5).unwrap();
    close("prop_test_1samp", pr1["z"], 2.0);
    let pr2 = ll.prop_test_2samp(60, 100, 50, 100).unwrap();
    close("prop_test_2samp", pr2["z"], 1.4213381);
    let sg = ll.sign_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), null, 2.0).unwrap();
    close("sign_test", sg["p"], 0.625);
    let zt = ll.z_test_1samp(ll.array(list(10.0, 12.0, 14.0, 16.0, 18.0), null), 10.0, 4.0).unwrap();
    close("z_test", zt["z"], 2.2360680);
    let pt = ll.t_test_ind_pooled(h1, h2).unwrap();
    close("t_test_ind_pooled", pt["t"], -3.6742346);
    let fv = ll.f_test_var(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null)).unwrap();
    close("f_test_var", fv["f"], 0.25);
    let jb = ll.jarque_bera(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), null)).unwrap();
    close("jarque_bera", jb["jb"], 0.5673375);
    let k5 = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null);
    let kt = ll.kendall_tau(k5, k5).unwrap();
    close("kendall tau", kt["tau"], 1.0);
    close("kendall p", kt["p"], 0.0166666667);
    let adj = ll.p_adjust(ll.array(list(0.01, 0.04, 0.03, 0.005), null), "holm", 0.05).unwrap();
    chk("p_adjust holm", string(adj["p_adjusted"].to_list()), "[0.03, 0.06, 0.06, 0.02]");
    close("cohens_d", ll.cohens_d(h1, h3), -6.0);
    close("hedges_g", ll.hedges_g(h1, h3), -4.8);
    close("cliffs_delta", ll.cliffs_delta(ll.array(list(3.0, 4.0, 5.0), null), ll.array(list(1.0, 2.0, 3.0), null)), 0.8888889);
    close("power_z", ll.power_z_test(0.5, 64, 0.05), 0.9793266);
    chk("sample_size_z", ll.sample_size_z(0.5, 0.8, 0.05), "63");
    let gr = ll.grubbs_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 100.0), null), 0.05).unwrap();
    chk("grubbs", gr["is_outlier"], "true");
    let ks2 = ll.ks_test_2samp(h1, h3).unwrap();
    close("ks2 exact p", ks2["p"], 0.1);
    let lev = ll.levene_test(list(ll.array(list(1.0, 2.0, 3.0, 4.0), null), ll.array(list(2.0, 4.0, 6.0, 8.0), null)), "mean").unwrap();
    close("levene", lev["f"], 2.4);
    let om = ll.outlier_mask_iqr(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 100.0), null), 1.5);
    chk("outlier_mask_iqr", string(om.to_list()), "[false, false, false, false, false, true]");

    // ---- time series ----
    let tri2 = ll.array(list(1.0, 3.0, 6.0, 10.0, 15.0, 21.0), null);
    chk("diff_n", string(ll.diff_n(tri2, 2, 1).unwrap().to_list()), "[1.0, 1.0, 1.0, 1.0]");
    chk("integrate_n", string(ll.integrate_n(ll.diff_n(tri2, 2, 1).unwrap(), 2, 1, ll.array(list(1.0, 3.0), null)).unwrap().to_list()), "[1.0, 3.0, 6.0, 10.0, 15.0, 21.0]");
    let seas = ll.array(list(10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0), null);
    let si = ll.seasonal_index(seas, 4).unwrap();
    chk("seasonal_index", string(si["index"].to_list()), "[0.4, 0.8, 1.2, 1.6]");
    let ac = ll.acf(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0), null), 2).unwrap();
    close("acf(0)", ll.get1(ac["acf"], 0), 1.0);
    let lbx = ll.ljung_box(ll.array(list(1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0), null), 4, 0).unwrap();
    chk("ljung_box df", lbx["df"], "4");
    let rm2 = ll.rolling_mean(tri2, 3).unwrap();
    close("rolling_mean", ll.get1(rm2, 2), 3.3333333);

    // ---- regression diagnostics ----
    let dX = ll.array(list(list(1.0, 0.0), list(2.0, 1.0), list(3.0, 0.5), list(4.0, 2.0), list(5.0, 1.5), list(6.0, 0.0), list(7.0, 1.0), list(8.0, 2.5)), null);
    let dy = ll.array(list(3.1, 4.9, 6.4, 7.2, 9.1, 12.0, 13.1, 12.9), null);
    let dm = ll.ols(dX, dy, true).unwrap();
    let dci = ll.coef_ci(dm, 0.95).unwrap();
    close("coef_ci tcrit", dci["t_crit"], 2.5705818);
    close("durbin_watson", ll.durbin_watson(dm["resid"]), 2.4852413);
    close("vif", ll.get1(ll.vif(dX), 0), 1.3334489937543372);
    let dinf = ll.influence(dX, dy, true).unwrap();
    close("leverage sum", ll.sum(dinf["leverage"], null), 3.0);

    // ---- numpy surface: dtypes ----
    let dt_i = ll.array(list(1, 2, 300), null);
    chk("dtype_of", ll.dtype_of(dt_i), "int64");
    chk("astype uint8", string(ll.astype(dt_i, "uint8").to_list()), "[1, 2, 44]");
    chk("astype int8 neg", string(ll.astype(ll.array(list(-129, 128), null), "int8").to_list()), "[127, -128]");
    chk("iinfo uint8", ll.iinfo("uint8")["max"], "255");
    chk("dtype_info int16", ll.dtype_info("int16")["itemsize"], "2");
    chk("promote mixed", ll.promote_types("uint8", "int8"), "int16");
    chk("can_cast safe", ll.can_cast("uint8", "int16"), "true");
    chk("can_cast unsafe", ll.can_cast("int8", "uint8", "unsafe"), "true");

    // ---- creation ----
    chk("empty dtype", ll.dtype_of(ll.empty(list(2), "int32")), "int32");
    chk("identity", string(ll.identity(2, "int").to_list()), "[[1, 0], [0, 1]]");
    chk("diagflat", string(ll.diagflat(ll.array(list(1, 2), null), 1).to_list()), "[[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]");
    chk("tri", string(ll.tri(2, 3, 0, "int").to_list()), "[[1, 0, 0], [1, 1, 0]]");
    chk("triu_indices", string(ll.triu_indices(3, 0, null)[0].to_list()), "[0, 0, 0, 1, 1, 2]");
    chk("indices shape", ll.shape_str(ll.indices(list(2, 3)).shape), "(2, 2, 3)");
    chk("fromfunction", string(ll.fromfunction(fn(ix) { return float(ix[0] * 10 + ix[1]); }, list(2, 2), "int").to_list()), "[[0, 1], [10, 11]]");
    chk("geomspace", string(ll.geomspace(1.0, 1000.0, 4, true).to_list()), "[1.0, 10.0, 100.0, 1000.0]");
    chk("frombuffer", string(ll.frombuffer(hex_decode("0102ff"), "int8", null, 0).to_list()), "[1, 2, -1]");

    // ---- advanced indexing ----
    let axv = ll.array(list(list(10, 20, 30), list(40, 50, 60)), null);
    let axi = ll.array(list(list(2, 1, 0), list(0, 0, 1)), null);
    chk("take_along_axis", string(ll.take_along_axis(axv, axi, 1).to_list()), "[[30, 20, 10], [40, 40, 50]]");
    chk("extract", string(ll.extract(ll.greater(axv, 25.0), axv).to_list()), "[30, 40, 50, 60]");
    chk("choose_index", string(ll.choose_index(ll.array(list(0, 1, 0), null), list(ll.array(list(1, 2, 3), null), ll.array(list(9, 8, 7), null))).to_list()), "[1.0, 8.0, 3.0]");
    chk("broadcast_arrays", ll.shape_str(ll.broadcast_arrays(list(ll.zeros(list(2, 1)), ll.zeros(list(1, 3))))[0].shape), "(2, 3)");
    chk("column_stack", string(ll.column_stack(list(ll.array(list(1, 2), null), ll.array(list(3, 4), null))).to_list()), "[[1, 3], [2, 4]]");
    chk("hsplit", string(len(ll.hsplit(axv, 3))), "3");

    // ---- ufunc methods ----
    let fr2 = ll.frexp(ll.array(list(3.0, -4.0), null));
    chk("frexp mantissa", string(fr2["mantissa"].to_list()), "[0.75, -0.5]");
    chk("frexp exponent", string(fr2["exponent"].to_list()), "[2, 3]");
    let dm2 = ll.divmod(ll.array(list(7, -7), null), ll.array(list(3, 3), null));
    chk("divmod quotient", string(dm2["quotient"].to_list()), "[2.0, -3.0]");
    chk("ufunc_reduce", string(ll.ufunc_reduce(axv, "add", 1).to_list()), "[60.0, 150.0]");
    chk("ufunc_accumulate", string(ll.ufunc_accumulate(ll.array(list(1, 2, 3), null), "multiply", null).to_list()), "[1.0, 2.0, 6.0]");
    chk("ufunc_outer", string(ll.ufunc_outer(ll.array(list(1, 2), null), ll.array(list(3, 4), null), "multiply").to_list()), "[[3.0, 4.0], [6.0, 8.0]]");
    chk("fmax", string(ll.fmax(ll.array(list(1.0, nan()), null), ll.array(list(2.0, 5.0), null)).to_list()), "[2.0, 5.0]");

    // ---- aggregations ----
    let gap = ll.array(list(1.0, nan(), 3.0, 4.0), null);
    close("nanquantile", ll.nanquantile(gap, 0.5), 3.0);
    chk("nancumsum", string(ll.nancumsum(gap, null).to_list()), "[1.0, 1.0, 4.0, 8.0]");
    close("average", ll.average(ll.array(list(1.0, 2.0, 3.0), null), list(1.0, 1.0, 2.0), null, false), 2.25);
    chk("histogram", string(ll.histogram(ll.array(list(1.0, 2.0, 2.0, 3.0), null), 2, list(1.0, 3.0), false, null)["hist"].to_list()), "[1.0, 3.0]");
    // bin strategies & histogram_bin_edges
    chk("hist_bin_edges int", ll.histogram_bin_edges(ll.array(list(1.0, 2.0, 3.0), null), 2, list(1.0, 3.0), null).str(), "[1.0, 2.0, 3.0]");
    chk("hist_bin_edges edges list", ll.histogram_bin_edges(ll.array(list(1.0, 5.0), null), list(1.0, 2.0, 5.0), null, null).str(), "[1.0, 2.0, 5.0]");
    chk("hist_bin_edges sturges n", ll.histogram_bin_edges(ll.array(list(1.0, 2.0, 3.0, 4.0), null), "sturges", null, null).size(), "4");
    chk("histogram sturges", string(ll.histogram(ll.array(list(1.0, 2.0, 3.0, 4.0), null), "sturges", null, false, null)["hist"].to_list()), "[1.0, 1.0, 2.0]");
    chk("histogram fd const", ll.histogram(ll.array(list(2.0, 2.0, 2.0), null), "fd", null, false, null)["hist"].size(), "1");
    chk("histogram doane tiny", ll.histogram(ll.array(list(1.0, 2.0), null), "doane", null, false, null)["hist"].size(), "1");
    let bad_bin_ok = false;
    try {
        ll.histogram_bin_edges(ll.array(list(1.0), null), "nope", null, null);
    } catch (_e) {
        bad_bin_ok = true;
    }
    chk("histogram bad strategy", bad_bin_ok, "true");
    chk("searchsorted", string(ll.searchsorted(ll.array(list(1.0, 3.0, 5.0), null), list(3.0), "right").to_list()), "[2]");
    chk("ediff1d", string(ll.ediff1d(ll.array(list(1.0, 4.0), null), null, null).to_list()), "[3.0]");
    close("trapezoid", ll.trapezoid(ll.array(list(1.0, 2.0, 3.0), null), null, 1.0, null), 4.0);

    // ---- Generator ----
    let grng = ll.default_rng(42);
    chk("default_rng", grng.random(list(2)).str(), "[0.0784, 0.6485]");
    chk("MT19937 numpy parity", ll.legacy_rng(0).random(list(2)).str(), "[0.5488, 0.7152]");
    chk("permutation sorted", string(ll.sort(grng.permutation(4), false).to_list()), "[0, 1, 2, 3]");
    chk("mvnormal shape", ll.shape_str(grng.multivariate_normal(list(0.0, 0.0), list(list(1.0, 0.0), list(0.0, 1.0)), 3).shape), "(3, 2)");

    // ---- linalg / fft / poly ----
    let lm = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    close("vdot", ll.vdot(lm, lm), 30.0);
    chk("inner", string(ll.inner(lm, lm).to_list()), "[[5.0, 11.0], [11.0, 25.0]]");
    chk("einsum diagonal", string(ll.einsum_multi("ii->i", list(lm)).to_list()), "[1.0, 4.0]");
    let fg = ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null);
    let fgrid = ll.fftn(fg, null);
    chk("fftn shape", ll.shape_str(fgrid.shape), "(2, 3, 2)");
    close("fftn dc", fgrid.data[0], 21.0);
    chk("fftfreq", string(ll.fftfreq(5, 1.0).to_list()), "[0.0, 0.2, 0.4, -0.4, -0.2]");
    chk("hfft", string(ll.hfft(ll.array(list(1.0, 2.0, 3.0), null), 4).to_list()), "[8.0, -2.0, 0.0, -2.0]");
    let pp = ll.array(list(1.0, 0.0, -1.0), null);
    chk("polyadd", string(ll.polyadd(pp, ll.array(list(1.0, 1.0), null)).to_list()), "[1.0, 1.0, 0.0]");
    chk("polymul", string(ll.polymul(pp, ll.array(list(1.0, 1.0), null)).to_list()), "[1.0, 1.0, -1.0, -1.0]");
    chk("polycompanion", string(ll.polycompanion(pp).to_list()), "[[0.0, 1.0], [1.0, 0.0]]");

    // ---- parity fixes found by tools/crosscheck_numpy.py ----
    // degrees/radians had their conversion factors swapped, so each returned
    // the other's answer.
    chk("degrees", string(ll.degrees(ll.array(list(0.0, 1.5707963267948966), null)).to_list()), "[0.0, 90.0]");
    chk("radians", string(ll.radians(ll.array(list(0.0, 180.0), null)).to_list()), "[0.0, 3.141592653589793]");
    // numpy.mod is floor-based (sign of the divisor), not C fmod.
    chk("modulo int neg", ll.modulo(-7, 3).data[0], 2);
    chk("modulo int neg2", ll.modulo(7, -3).data[0], -2);
    chk("modulo float neg", ll.modulo(-1.5, 1.0).data[0], 0.5);
    // numpy.digitize returns the count of edges <= x (0 for underflow).
    chk("digitize", string(ll.digitize(ll.array(list(-2.5, 0.5, 3.0), null), ll.array(list(-3.0, -1.0, 0.0, 1.0, 3.0), null)).to_list()), "[1, 3, 5]");

    // ---- npy io ----
    try {
        dir_create("build/tmp");
    } catch (_e2) {
        let ignored = 0;
    }
    ll.save("build/tmp/diff.npy", fg);
    chk("npy roundtrip", string(ll.load("build/tmp/diff.npy").unwrap().to_list()), "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");
    ll.save("build/tmp/diff_u8.npy", ll.astype(ll.array(list(1, 200), null), "uint8"));
    chk("npy uint8", ll.dtype_of(ll.load("build/tmp/diff_u8.npy").unwrap()), "uint8");
    ll.savez("build/tmp/diff.npz", map("m", fg));
    chk("npz member", string(ll.load_npz("build/tmp/diff.npz").unwrap()["m"].to_list()), "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");
    ll.savetxt("build/tmp/diff.txt", fg, "%.2f", ",");
    chk("loadtxt", string(ll.loadtxt("build/tmp/diff.txt", ",", 0, "float64").to_list()), "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");

    // ---- text IO width: loadtxt max_rows/comments, genfromtxt, fromfile ----
    chk("loadtxt max_rows", string(ll.loadtxt("build/tmp/diff.txt", ",", 0, "float64", 1).to_list()), "[1.0, 2.0, 3.0]");
    write_file("build/tmp/diff_comments.txt", "// note\n1 2\n3 4\n");
    chk("loadtxt comments", string(ll.loadtxt("build/tmp/diff_comments.txt", null, 0, "float64", -1, "//").to_list()), "[[1.0, 2.0], [3.0, 4.0]]");
    chk("genfromtxt basic", string(ll.genfromtxt("build/tmp/diff.txt", ",").to_list()), "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");
    write_file("build/tmp/diff_gft_head.txt", "A B\n1 2\n3 4\n5 6\n");
    chk("genfromtxt skip header/footer", string(ll.genfromtxt("build/tmp/diff_gft_head.txt", null, 1, 1).to_list()), "[[1.0, 2.0], [3.0, 4.0]]");
    write_file("build/tmp/diff_gft_miss.csv", "x,y\n1,2\nNA,4\n3,N/A\n,5\n4,nan\n");
    chk("genfromtxt missing", string(ll.genfromtxt("build/tmp/diff_gft_miss.csv", ",", 1, 0, "#", list("NA", "N/A", ""), null, true).to_list()), "[[1.0, 2.0], [NaN, 4.0], [3.0, NaN], [NaN, 5.0], [4.0, NaN]]");
    chk("genfromtxt filling", string(ll.genfromtxt("build/tmp/diff_gft_miss.csv", ",", 1, 0, "#", list("NA", "N/A", ""), -1.0, true).to_list()), "[[1.0, 2.0], [-1.0, 4.0], [3.0, -1.0], [-1.0, 5.0], [4.0, NaN]]");
    write_file("build/tmp/diff_gft_ragged.txt", "1 2 3\n4 5\n6 7 8\n");
    chk("genfromtxt invalid_raise false", string(ll.genfromtxt("build/tmp/diff_gft_ragged.txt", null, 0, 0, "#", null, null, false).to_list()), "[[1.0, 2.0, 3.0], [6.0, 7.0, 8.0]]");
    chk("genfromtxt max_rows", string(ll.genfromtxt("build/tmp/diff.txt", ",", 0, 0, "#", null, null, true, 1).to_list()), "[1.0, 2.0, 3.0]");
    chk("genfromtxt skiprows alias", string(ll.genfromtxt("build/tmp/diff_comments.txt", null, 0, 0, "#", null, null, true, -1, "float64", false, 1).to_list()), "[[1.0, 2.0], [3.0, 4.0]]");
    chk("genfromtxt dtype", ll.dtype_of(ll.genfromtxt("build/tmp/diff.txt", ",", 0, 0, "#", null, null, true, -1, "int32")), "int32");
    write_file("build/tmp/diff_gft_names.csv", "x,y\n1,2\n3,4\n");
    let gft_frame = ll.genfromtxt("build/tmp/diff_gft_names.csv", ",", 0, 0, "#", null, null, true, -1, "float64", true);
    chk("genfromtxt names", string(gft_frame.col_names) + string(gft_frame.col("y").to_list()), "[x, y][2.0, 4.0]");
    // raw little-endian bytes: [1.0, 2.0, 3.0] as float64
    write_bytes("build/tmp/diff_fromfile_f64.bin", hex_decode("000000000000f03f00000000000000400000000000000840"));
    chk("fromfile float64", string(ll.fromfile("build/tmp/diff_fromfile_f64.bin").to_list()), "[1.0, 2.0, 3.0]");
    // [1.5, 2.5] as float32; count stops after the first value
    write_bytes("build/tmp/diff_fromfile_f32.bin", hex_decode("0000c03f00002040"));
    chk("fromfile float32", string(ll.fromfile("build/tmp/diff_fromfile_f32.bin", "float32").to_list()), "[1.5, 2.5]");
    chk("fromfile count", string(ll.fromfile("build/tmp/diff_fromfile_f32.bin", "float32", 1).to_list()), "[1.5]");
    // [-1, 2] as int32; 1, 255, 128 as uint8; true, false, true as bool
    write_bytes("build/tmp/diff_fromfile_i32.bin", hex_decode("ffffffff02000000"));
    chk("fromfile int32", string(ll.fromfile("build/tmp/diff_fromfile_i32.bin", "int32").to_list()), "[-1, 2]");
    write_bytes("build/tmp/diff_fromfile_u8.bin", hex_decode("01ff80"));
    chk("fromfile uint8", string(ll.fromfile("build/tmp/diff_fromfile_u8.bin", "uint8").to_list()), "[1, 255, 128]");
    write_bytes("build/tmp/diff_fromfile_bool.bin", hex_decode("010001"));
    chk("fromfile bool", string(ll.fromfile("build/tmp/diff_fromfile_bool.bin", "bool").to_list()), "[true, false, true]");
    write_file("build/tmp/diff_fromfile_text.txt", "1,2,3,4,5,6\n");
    chk("fromfile text", string(ll.fromfile("build/tmp/diff_fromfile_text.txt", "float64", -1, ",").to_list()), "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]");
    chk("fromfile text count", string(ll.fromfile("build/tmp/diff_fromfile_text.txt", "float64", 4, ",").to_list()), "[1.0, 2.0, 3.0, 4.0]");
    write_bytes("build/tmp/diff_fromfile_trunc.bin", hex_decode("010203"));
    let trunc_threw = false;
    try {
        ll.fromfile("build/tmp/diff_fromfile_trunc.bin", "float64");
    } catch (_e3) {
        trunc_threw = true;
    }
    chk("fromfile truncated", trunc_threw, true);
    let dtype_threw = false;
    try {
        ll.fromfile("build/tmp/diff_fromfile_f64.bin", "complex128");
    } catch (_e4) {
        dtype_threw = true;
    }
    chk("fromfile unsupported dtype", dtype_threw, true);

    println("RESULT " + string(passed) + " " + string(failed));
    if failed > 0 {
        throw "differential test failed: " + string(failed) + " checks";
    }
}
