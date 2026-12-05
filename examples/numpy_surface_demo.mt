// numpy_surface_demo.mt — the NumPy-parity layer added in 0.5.0.
//
// Every line prints deterministic output so `spid3r test` can compare the
// tree, VM and native backends byte for byte.
//
//   spid3r run examples/numpy_surface_demo.mt

import "src/lib" as ll;

fn main() {
    println("== named dtypes ==");
    let raw = ll.array(list(1, 2, 300, -1), null);
    println("int64   " + raw.str());
    println("uint8   " + ll.astype(raw, "uint8").str());
    println("int8    " + ll.astype(raw, "int8").str());
    println("float32 " + string(ll.astype(ll.array(list(0.1), null), "float32").data[0]));
    println("limits  uint8 " + string(ll.iinfo("uint8")["min"]) + ".." + string(ll.iinfo("uint8")["max"]));
    println("promote uint8+int8 -> " + ll.promote_types("uint8", "int8"));
    println("cast    int8->uint8 safe=" + string(ll.can_cast("int8", "uint8")) + " unsafe=" + string(ll.can_cast("int8", "uint8", "unsafe")));

    println("");
    println("== constructors ==");
    println("tri     " + ll.tri(3, 4, 0, "int").str());
    println("diagflat " + ll.diagflat(ll.array(list(1, 2, 3), null), 0).str());
    println("geomspace " + ll.geomspace(1.0, 1000.0, 4, true).str());
    let ti = ll.triu_indices(3, 0, null);
    println("triu idx rows " + ti[0].str() + " cols " + ti[1].str());
    println("fromfunction " + ll.fromfunction(fn(ix) { return float(ix[0] * 10 + ix[1]); }, list(2, 3), "int").str());

    println("");
    println("== advanced indexing ==");
    let a = ll.array(list(list(10, 20, 30), list(40, 50, 60)), null);
    let pick = ll.array(list(list(2, 1, 0), list(0, 2, 1)), null);
    println("take_along_axis " + ll.take_along_axis(a, pick, 1).str());
    let target = ll.zeros(list(2, 3));
    ll.put_along_axis(target, pick, ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null), 1);
    println("put_along_axis  " + target.str());
    println("extract > 25    " + ll.extract(ll.greater(a, 25.0), a).str());
    println("block           " + ll.block(list(list(ll.ones(list(1, 2)), ll.zeros(list(1, 2))), list(ll.zeros(list(1, 2)), ll.ones(list(1, 2))))).str());

    println("");
    println("== ufunc methods ==");
    let x = ll.array(list(3.0, -4.0, 0.5), null);
    let fx = ll.frexp(x);
    println("frexp mantissa " + fx["mantissa"].str() + " exponent " + fx["exponent"].str());
    println("ldexp back     " + ll.ldexp(fx["mantissa"], fx["exponent"]).str());
    println("modf 3.75      " + string(ll.modf(ll.array(list(3.75), null))["fractional"].to_list()));
    println("reduce add ax1 " + ll.ufunc_reduce(a, "add", 1).str());
    println("accumulate     " + ll.ufunc_accumulate(ll.array(list(1, 2, 3, 4), null), "multiply", null).str());
    println("outer          " + ll.ufunc_outer(ll.array(list(1, 2), null), ll.array(list(3, 4), null), "multiply").str());

    println("");
    println("== aggregations ==");
    let gappy = ll.array(list(1.0, nan(), 3.0, 4.0), null);
    println("nancumsum   " + ll.nancumsum(gappy, null).str());
    println("nanquantile " + string(ll.nanquantile(gappy, 0.5)));
    println("average w   " + string(ll.average(ll.array(list(1.0, 2.0, 3.0), null), list(1.0, 1.0, 2.0), null, false)));
    let h = ll.histogram(gappy, 3, null, false, null);
    println("histogram   " + h["hist"].str());
    println("searchsorted " + ll.searchsorted(ll.array(list(1.0, 3.0, 5.0), null), list(0.0, 3.0, 9.0), "left").str());
    println("trapezoid   " + string(ll.trapezoid(ll.array(list(1.0, 2.0, 3.0), null), null, 1.0, null)));

    println("");
    println("== Generator ==");
    let rng = ll.default_rng(7);
    println("random   " + rng.random(list(4)).str());
    println("integers " + rng.integers(0, 100, list(4)).str());
    println("normal   " + rng.normal(0.0, 1.0, list(3)).str());
    println("perm     " + rng.permutation(6).str());
    println("legacy   " + ll.legacy_rng(0).random(list(3)).str());

    println("");
    println("== linalg / fft / poly ==");
    let m = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    println("vdot     " + string(ll.vdot(m, m)));
    println("inner    " + ll.inner(m, m).str());
    println("multi_dot " + ll.multi_dot(list(m, m, ll.eye(2, null))).str());
    println("einsum   " + ll.einsum_multi("ij,jk->ik", list(m, m)).str());
    let grid = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    println("fftn shape " + ll.shape_str(ll.fftn(grid, null).shape));
    println("fftfreq    " + ll.fftfreq(4, 1.0).str());
    let p = ll.array(list(1.0, 0.0, -1.0), null);
    println("polymul  " + ll.polymul(p, ll.array(list(1.0, 1.0), null)).str());
    println("polydiv  " + ll.polydiv(p, ll.array(list(1.0, 1.0), null))["quotient"].str());
    println("companion " + ll.polycompanion(p).str());

    println("");
    println("== .npy round trip ==");
    try {
        dir_create("build/tmp");
    } catch (_e) {
        let ignored = 0;
    }
    ll.save("build/tmp/numpy_surface.npy", grid);
    let back = ll.load("build/tmp/numpy_surface.npy").unwrap();
    println("saved/loaded " + back.str() + " dtype " + ll.dtype_of(back));
    ll.savez("build/tmp/numpy_surface.npz", map("grid", grid));
    println("npz keys " + string(ll.load_npz("build/tmp/numpy_surface.npz").unwrap().keys()));
}
