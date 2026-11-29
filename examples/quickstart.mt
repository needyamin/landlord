// quickstart.mt — first contact with landlord: arrays, broadcasting,
// vectorized math and reductions.
//
// Run from the package root:  spid3r run examples/quickstart.mt
// (after `spkg install landlord` inside a project, import "landlord/lib".)

import "src/lib" as ll;

fn main() {
    println("== construction ==");
    let a = ll.array(list(list(1, 2, 3), list(4, 5, 6)), null);
    println("int matrix (dtype " + a.dtype + "):");
    println(a.str());

    let w = ll.linspace(0.0, ll.PI, 5, true);
    println("linspace: " + w.str());

    println("");
    println("== broadcasting ==");
    // every elementwise op broadcasts: (2,3) + (3,) aligns on the right
    let scaled = ll.add(ll.multiply(a, 10.0), ll.array(list(100, 10, 1), null));
    println("a*10 + [100, 10, 1]:");
    println(scaled.str());

    // column vector times row vector = outer product
    let col = ll.array(list(list(1), list(2), list(3)), null);
    let row = ll.array(list(list(10, 20, 30)), null);
    println("column x row:");
    println(ll.multiply(col, row).str());

    println("");
    println("== vectorized math ==");
    let xs = ll.arange(1.0, 5.0, 1.0);
    println("xs:          " + xs.str());
    println("xs^2:        " + ll.square(xs).str());
    println("sqrt(xs):    " + ll.sqrt(xs).str());
    println("exp(xs):     " + ll.exp(xs).str());
    println("sin(xs/2):   " + ll.sin(ll.divide(xs, 2.0)).str());
    println("xs > 2:      " + ll.greater(xs, 2.0).str());
    println("clip(xs,2,3):" + ll.clip(xs, 2.0, 3.0).str());

    println("");
    println("== masked select ==");
    let picked = ll.where(ll.greater(xs, 2.0), xs, ll.multiply(xs, -1.0));
    println("where(xs>2, xs, -xs): " + picked.str());

    println("");
    println("== reductions ==");
    println("sum=" + string(ll.sum(xs, null)) + " mean=" + string(ll.mean(xs, null)));
    println("min=" + string(ll.min(xs, null)) + " max=" + string(ll.max(xs, null)) + " ptp=" + string(ll.ptp(xs)));
    println("argmax=" + string(ll.argmax(xs)) + " std=" + string(ll.std(xs, 1)));
    println("cumsum: " + ll.cumsum(xs).str());
    println("q25/q50/q75 = " + string(ll.percentile(xs, 25.0)) + " / " + string(ll.percentile(xs, 50.0)) + " / " + string(ll.percentile(xs, 75.0)));

    println("");
    println("== elementwise selection counts ==");
    println("count_true(xs > 2) = " + string(ll.count_true(ll.greater(xs, 2.0))));
    println("nonzero: " + ll.nonzero(ll.array(list(0.0, 7.0, 0.0, 9.0), null)).str());
}
