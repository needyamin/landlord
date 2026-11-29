// advanced_demo.mt — slicing, N-D reductions and the SVD toolkit.
//
// Run from the package root:  spid3r run examples/advanced_demo.mt

import "src/lib" as ll;

fn main() {
    let cube = ll.arange(0.0, 24.0, 1.0).reshape(list(2, 3, 4));
    println("== a 2 x 3 x 4 tensor ==");
    println(cube.str());

    println("");
    println("== slicing (start, stop, step per axis) ==");
    println("rows 1..2 of the first plane:");
    println(ll.slice(cube, list(0, list(1, 3), null)).str());
    println("every second column, reversed:");
    println(ll.slice(cube, list(0, null, list(null, null, -2))).str());
    println("single index drops the axis: shape " + ll.shape_str(ll.slice(cube, list(0, 1, null)).shape));

    println("");
    println("== N-D reductions along any axis ==");
    println("sum over axis 0:  " + ll.sum(cube, 0).str());
    println("mean over axis 2: " + ll.mean(cube, 2).str());
    println("argmax over axis 1: " + ll.argmax(cube, 1).str());
    println("std over axis 2, keepdims: " + ll.std(cube, 0, 2, true).str());
    println("running total along axis 1:");
    println(ll.cumsum(cube, 1).str());

    println("");
    println("== boolean masks ==");
    let plane = ll.slice(cube, list(0, null, null));
    let hot = ll.greater(plane, 5.0);
    println("plane > 5: " + ll.boolean_index(plane, hot).str());
    println("masked fill:");
    println(ll.masked_fill(plane, hot, 0.0).str());

    println("");
    println("== LU / SVD / pseudo-inverse ==");
    let a = ll.array(list(list(4.0, 1.0, 2.0), list(2.0, 3.0, 5.0), list(1.0, 6.0, 2.0)), null);
    let lu = ll.lu(a).unwrap();
    println("P A == L U : " + string(ll.allclose(ll.matmul(lu["p"], a), ll.matmul(lu["l"], lu["u"]))));
    println("det via LU: " + string(ll.det(a)));

    let sv = ll.svd(a).unwrap();
    println("singular values: " + sv["s"].str());
    let rebuilt = ll.matmul(ll.matmul(sv["u"], ll.diag(sv["s"])), sv["vt"]);
    println("A == U S V^T : " + string(ll.allclose(rebuilt, a)));

    let pin = ll.pinv(a);
    println("A A+ A == A : " + string(ll.allclose(ll.matmul(ll.matmul(a, pin), a), a)));

    println("");
    println("== least squares fit ==");
    // y = 2 + 3x with a little noise
    let xs = ll.arange(0.0, 6.0, 1.0);
    let ys = ll.array(list(2.1, 5.2, 7.8, 11.1, 14.2, 16.9), null);
    let design = ll.vander(xs, 2);          // columns: x, 1
    let fit = ll.lstsq(design, ys).unwrap();
    println("slope = " + string(fit["x"].data[0]) + ", intercept = " + string(fit["x"].data[1]));
    println("residual = " + string(fit["residual"]));

    println("");
    println("== index arithmetic ==");
    let idx = ll.unravel_index(17, list(2, 3, 4));
    println("flat 17 -> " + string(idx) + " -> flat " + string(ll.ravel_multi_index(idx, list(2, 3, 4))));
    println("broadcast [1, 2] to 3 x 2:");
    println(ll.broadcast_to(ll.array(list(1.0, 2.0), null), list(3, 2)).str());
}
