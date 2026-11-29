// linalg_demo.mt — linear algebra: products, determinants, solving systems,
// least squares via QR, eigenvalues and norms.
//
// Run from the package root:  spid3r run examples/linalg_demo.mt

import "src/lib" as ll;

fn main() {
    println("== matrix products ==");
    let a = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    let b = ll.array(list(list(5.0, 6.0), list(7.0, 8.0)), null);
    println("A @ B:");
    println(ll.matmul(a, b).str());
    println("A @ v (v = [1, -1]): " + ll.matmul(a, ll.array(list(1.0, -1.0), null)).str());

    println("");
    println("== determinant & inverse ==");
    let m = ll.array(list(list(4.0, 1.0), list(2.0, 3.0)), null);
    println("det(M) = " + string(ll.det(m)));
    let inv = ll.inv(m);
    println("M^-1:");
    println(inv.str());
    println("M @ M^-1 (identity):");
    println(ll.matmul(m, inv).str());

    println("");
    println("== solving linear systems ==");
    // 2x +  y =  5
    //  x + 3y = 10
    let coeffs = ll.array(list(list(2.0, 1.0), list(1.0, 3.0)), null);
    let rhs = ll.array(list(5.0, 10.0), null);
    let sol = ll.solve(coeffs, rhs);
    println("x = " + string(ll.get1(sol, 0)) + ", y = " + string(ll.get1(sol, 1)));

    println("");
    println("== least squares via polyfit (normal equations) ==");
    let px = ll.array(list(0.0, 1.0, 2.0, 3.0), null);
    let py = ll.array(list(1.1, 3.0, 4.9, 7.2), null);
    let fit = ll.polyfit(px, py, 1);
    println("fit y ~ a*x + b: a=" + string(ll.get1(fit, 0)) + " b=" + string(ll.get1(fit, 1)));

    println("");
    println("== eigenvalues (symmetric) ==");
    let sym = ll.array(list(list(2.0, 1.0), list(1.0, 2.0)), null);
    let res = ll.eig(sym);
    println("values: " + res.unwrap()["values"].str());
    println("vectors (columns):");
    println(res.unwrap()["vectors"].str());

    println("");
    println("== norms & geometry ==");
    let v = ll.array(list(3.0, 4.0), null);
    println("|v|_2=" + string(ll.norm(v, null)) + " |v|_1=" + string(ll.norm(v, 1)) + " |v|_inf=" + string(ll.norm(v, "inf")));
    println("cross([1,0,0],[0,1,0]) = " + ll.cross(ll.array(list(1.0, 0.0, 0.0), null), ll.array(list(0.0, 1.0, 0.0), null)).str());
    println("trace(M)=" + string(ll.trace(m)) + " rank(M)=" + string(ll.matrix_rank(m)));
    println("cond(sym) = " + string(ll.cond(sym)));
}
