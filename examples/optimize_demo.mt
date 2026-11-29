// optimize_demo.mt — scalar and multivariate minimisers.
//
// Run from the package root:  spid3r run examples/optimize_demo.mt

import "src/lib" as ll;

fn main() {
    println("== golden section (1-D, derivative free) ==");
    let f1 = fn(x) { return (x - 3.0) * (x - 3.0) + 2.0; };
    let g = ll.golden_section(f1, -10.0, 10.0, 1.0e-10, 300).unwrap();
    println("min x  = " + string(g["x"][0]));
    println("f(x)   = " + string(g["fx"]));
    println("iters  = " + string(g["iterations"]) + ", converged = " + string(g["converged"]));

    println("");
    println("== Rosenbrock valley (2-D, Nelder-Mead) ==");
    let rosen = fn(v) {
        let x = v[0];
        let y = v[1];
        let a = 1.0 - x;
        let b = y - x * x;
        return a * a + 100.0 * b * b;
    };
    let nm = ll.nelder_mead(rosen, list(-1.2, 1.0), 1.0e-12, 4000).unwrap();
    println("x = " + string(nm["x"]) + "  f = " + string(nm["fx"]));
    println("iters = " + string(nm["iterations"]) + ", converged = " + string(nm["converged"]));

    println("");
    println("== gradient descent on an ill-conditioned bowl ==");
    // f = (x-2)^2 + 50 (y+1)^2 : curvature 2 vs 100, so plain GD crawls
    let bowl = fn(v) { return (v[0] - 2.0) * (v[0] - 2.0) + 50.0 * (v[1] + 1.0) * (v[1] + 1.0); };
    let bowl_grad = fn(v) { return list(2.0 * (v[0] - 2.0), 100.0 * (v[1] + 1.0)); };
    let gd = ll.gradient_descent(bowl, bowl_grad, list(0.0, 0.0), 0.01, 5000, 1.0e-9, 0.0).unwrap();
    println("plain      x = " + string(gd["x"]) + "  iters = " + string(gd["iterations"]));
    let gm = ll.gradient_descent(bowl, bowl_grad, list(0.0, 0.0), 0.01, 5000, 1.0e-9, 0.9).unwrap();
    println("momentum   x = " + string(gm["x"]) + "  iters = " + string(gm["iterations"]));
    let ad = ll.adam(bowl, bowl_grad, list(0.0, 0.0), 0.1, 5000, 1.0e-9).unwrap();
    println("adam       x = " + string(ad["x"]) + "  iters = " + string(ad["iterations"]));

    println("");
    println("== gradients without calculus ==");
    let grad = ll.numerical_gradient(rosen, list(0.5, 0.5), 1.0e-6);
    println("numeric grad at (0.5, 0.5) = " + grad.str());

    println("");
    println("== Armijo backtracking line search ==");
    let dir = list(1.0, -1.0);
    let step = ll.line_search_armijo(bowl, list(0.0, 0.0), dir, list(-4.0, 100.0), 1.0, 1.0e-4);
    println("accepted step along (1, -1) = " + string(step));

    println("");
    println("== fitting a curve by minimising squared error ==");
    // fit y = a * exp(-b * x) to noisy samples
    let xs = ll.linspace(0.0, 4.0, 9, true);
    let ys = ll.array(list(2.0, 1.35, 0.92, 0.61, 0.42, 0.28, 0.19, 0.13, 0.09), null);
    let loss = fn(p) {
        let a = p[0];
        let b = p[1];
        let acc = 0.0;
        let i = 0;
        while i < xs.size() {
            let model = a * exp(-b * ll.get1(xs, i));
            let d = model - ll.get1(ys, i);
            acc += d * d;
            i += 1;
        }
        return acc;
    };
    let fit = ll.nelder_mead(loss, list(1.0, 0.5), 1.0e-14, 5000).unwrap();
    println("a = " + string(fit["x"][0]) + "  b = " + string(fit["x"][1]));
    println("final loss = " + string(fit["fx"]));
}
