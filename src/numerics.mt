// numerics.mt — numerical methods for landlord.
//
//   * FFT: iterative radix-2 Cooley–Tukey over (re, im) pairs
//   * integration: trapezoid & Simpson
//   * root finding: bisection, Newton (numeric derivative), secant
//   * ODE: Euler & classic Runge–Kutta 4
//   * interpolation: linear interp with endpoint clamping
//   * polynomials: polyval / polyfit / polyder / polyint / roots
//   * tolerant comparisons: isclose / allclose
//
// All division is guarded; integration steps divide only by checked spans.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;
import "ops" as ops;
import "manip" as mn;
import "linalg" as la;

// ---------------------------------------------------------------------------
// tolerant comparison
// ---------------------------------------------------------------------------

/// Scalar |a - b| <= atol + rtol * |b|.
public fn isclose(a: float, b: float, rtol: float = 1.0e-5, atol: float = 1.0e-8) -> bool {
    if is_nan(a) {
        if is_nan(b) {
            return true;
        }
        return false;
    }
    if is_nan(b) {
        return false;
    }
    if a == inf() {
        if b == inf() {
            return true;
        }
        return false;
    }
    if a == -inf() {
        if b == -inf() {
            return true;
        }
        return false;
    }
    let d = mf.m_abs(a - b);
    let limit = atol + rtol * mf.m_abs(b);
    return d <= limit;
}

/// Elementwise closeness of two arrays (broadcasting applies) -> bool array.
public fn allclose_elem(a, b, rtol: float = 1.0e-5, atol: float = 1.0e-8) {
    let left = ops.add(a, 0.0);
    let right = ops.add(b, 0.0);
    let diff = ops.abs(ops.subtract(left, right));
    let scale = ops.add(ops.multiply(ops.abs(right), mf.m_abs(rtol)), atol);
    let ok_arr = ops.less_equal(diff, scale);
    return ok_arr;
}

/// True when every pair of elements is close.
public fn allclose(a, b, rtol: float = 1.0e-5, atol: float = 1.0e-8) -> bool {
    return ops.all(allclose_elem(a, b, rtol, atol));
}

// ---------------------------------------------------------------------------
// FFT (radix-2, iterative)
// ---------------------------------------------------------------------------

/// Smallest power of two >= n (n >= 1).
public fn next_pow2(n: int) -> int {
    if n < 1 {
        return 1;
    }
    let p = 1;
    while p < n {
        p *= 2;
    }
    return p;
}

fn check_pow2(who: string, n: int) {
    if n < 1 {
        throw who + ": length must be >= 1";
    }
    if n != next_pow2(n) {
        throw who + ": length " + string(n) + " is not a power of two (pad with manip.pad or use next_pow2)";
    }
}

/// Forward FFT of a 1-D real array -> (n, 2) float array with [re, im] pairs.
public fn fft(a) {
    core.check_array_pub("fft", a);
    if len(a.shape) != 1 {
        throw "fft: requires a 1-D array";
    }
    let re = list();
    let im = list();
    let i = 0;
    while i < a.shape[0] {
        re.push(core.to_float_safe(a.data[i]));
        im.push(0.0);
        i += 1;
    }
    let res = fft_core(re, im, false);
    let out = res.unwrap();
    return pack_pairs(out["re"], out["im"]);
}

/// Inverse FFT. Input may be a (n, 2) [re, im] array or a 1-D real array.
/// Returns the same complex (n, 2) layout, scaled by 1/n.
public fn ifft(a) {
    core.check_array_pub("ifft", a);
    let re = list();
    let im = list();
    if len(a.shape) == 1 {
        let i = 0;
        while i < a.shape[0] {
            re.push(core.to_float_safe(a.data[i]));
            im.push(0.0);
            i += 1;
        }
    } elif len(a.shape) == 2 {
        if a.shape[1] != 2 {
            throw "ifft: complex input must be (n, 2)";
        }
        let n = a.shape[0];
        let i2 = 0;
        while i2 < n {
            re.push(core.to_float_safe(a.data[i2 * 2]));
            im.push(core.to_float_safe(a.data[i2 * 2 + 1]));
            i2 += 1;
        }
    } else {
        throw "ifft: input must be 1-D or (n, 2)";
    }
    let res = fft_core(re, im, true);
    let out = res.unwrap();
    return pack_pairs(out["re"], out["im"]);
}

fn pack_pairs(re: list, im: list) {
    let data = list();
    let i = 0;
    while i < len(re) {
        data.push(re[i]);
        data.push(im[i]);
        i += 1;
    }
    return new NDArray(list(len(re), 2), data, "float");
}

/// Magnitude spectrum of an FFT result: |X[k]| for each bin (1-D array).
public fn fft_mag(a) {
    core.check_array_pub("fft_mag", a);
    if len(a.shape) == 1 {
        // real input: treat as fft output re only
        let data = list();
        let i = 0;
        while i < a.shape[0] {
            data.push(mf.m_abs(core.to_float_safe(a.data[i])));
            i += 1;
        }
        return new NDArray(list(a.shape[0]), data, "float");
    }
    if a.shape[1] != 2 {
        throw "fft_mag: input must be (n, 2)";
    }
    let data = list();
    let n = a.shape[0];
    let i2 = 0;
    while i2 < n {
        let re = core.to_float_safe(a.data[i2 * 2]);
        let im = core.to_float_safe(a.data[i2 * 2 + 1]);
        data.push(mf.m_sqrt(re * re + im * im));
        i2 += 1;
    }
    return new NDArray(list(n), data, "float");
}

// In-place iterative radix-2 FFT on parallel re/im lists.
fn fft_core(re: list, im: list, inverse: bool) {
    let n = len(re);
    check_pow2("fft", n);
    // bit-reversal permutation
    let j = 0;
    let i = 1;
    while i < n {
        let bit = n >> 1;
        while (j & bit) != 0 {
            j -= bit;
            bit = bit >> 1;
        }
        j += bit;
        if i < j {
            let tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            let ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
        i += 1;
    }
    // butterfly passes
    let span = 2;
    while span <= n {
        let half = span / 2;
        let ang = 6.283185307179586476925286766559 / float(span);
        if inverse {
            ang = -ang;
        }
        let step_i = 0;
        while step_i < n {
            let k = 0;
            while k < half {
                let wr = mf.m_cos(ang * float(k));
                let wi = mf.m_sin(ang * float(k));
                let a_idx = step_i + k;
                let b_idx = a_idx + half;
                let xr = re[b_idx] * wr - im[b_idx] * wi;
                let xi = re[b_idx] * wi + im[b_idx] * wr;
                re[b_idx] = re[a_idx] - xr;
                im[b_idx] = im[a_idx] - xi;
                re[a_idx] = re[a_idx] + xr;
                im[a_idx] = im[a_idx] + xi;
                k += 1;
            }
            step_i += span;
        }
        span *= 2;
    }
    if inverse {
        let inv_n = 1.0 / float(n);
        let i2 = 0;
        while i2 < n {
            re[i2] = re[i2] * inv_n;
            im[i2] = im[i2] * inv_n;
            i2 += 1;
        }
    }
    return ok(map("re", re, "im", im));
}

/// Circular convolution of two 1-D arrays via FFT (length = max, padded to
/// power of two).
public fn convolve_fft(a, b) {
    core.check_array_pub("convolve_fft", a);
    core.check_array_pub("convolve_fft", b);
    let na = a.shape[0];
    let nb = b.shape[0];
    let n = na;
    if nb > n {
        n = nb;
    }
    let need = na + nb - 1;
    let size = next_pow2(need);
    // zero-pad both to `size`
    let pa = mn.pad(a, list(list(0, size - na)), 0.0);
    let pb = mn.pad(b, list(list(0, size - nb)), 0.0);
    let fa = fft(pa);
    let fb = fft(pb);
    // complex multiply
    let re = list();
    let im = list();
    let i = 0;
    while i < size {
        let ar = fa.data[i * 2];
        let ai = fa.data[i * 2 + 1];
        let br = fb.data[i * 2];
        let bi = fb.data[i * 2 + 1];
        re.push(ar * br - ai * bi);
        im.push(ar * bi + ai * br);
        i += 1;
    }
    let cres = fft_core(re, im, true);
    let c = cres.unwrap();
    let data = list();
    i = 0;
    while i < need {
        data.push(c["re"][i]);
        i += 1;
    }
    return new NDArray(list(need), data, "float");
}

// ---------------------------------------------------------------------------
// integration
// ---------------------------------------------------------------------------

/// Trapezoidal integration of y over x (x defaults to unit spacing).
public fn trapz(y, x) -> float {
    core.check_array_pub("trapz", y);
    if len(y.shape) != 1 {
        throw "trapz: requires a 1-D array";
    }
    let n = y.shape[0];
    if n < 2 {
        return 0.0;
    }
    let xs = x;
    if xs == null {
        let total = 0.0;
        let i = 1;
        while i < n {
            total += (core.to_float_safe(y.data[i]) + core.to_float_safe(y.data[i - 1])) / 2.0;
            i += 1;
        }
        return total;
    }
    core.check_array_pub("trapz", xs);
    if len(xs.shape) != 1 {
        if xs.shape[0] != n {
            throw "trapz: x length must match y";
        }
    }
    if xs.shape[0] != n {
        throw "trapz: x length must match y";
    }
    let total2 = 0.0;
    let i2 = 1;
    while i2 < n {
        let dx = core.to_float_safe(xs.data[i2]) - core.to_float_safe(xs.data[i2 - 1]);
        total2 += dx * (core.to_float_safe(y.data[i2]) + core.to_float_safe(y.data[i2 - 1])) / 2.0;
        i2 += 1;
    }
    return total2;
}

/// Simpson's 1/3 rule (requires an odd number of points; uniform x optional).
public fn simpson(y, x) -> float {
    core.check_array_pub("simpson", y);
    if len(y.shape) != 1 {
        throw "simpson: requires a 1-D array";
    }
    let n = y.shape[0];
    if n < 3 {
        return trapz(y, x);
    }
    if n % 2 == 0 {
        throw "simpson: Simpson's rule needs an odd number of points";
    }
    let xs = x;
    if xs != null {
        core.check_array_pub("simpson", xs);
        if xs.shape[0] != n {
            throw "simpson: x length must match y";
        }
    }
    let h = 1.0;
    if xs != null {
        h = (core.to_float_safe(xs.data[n - 1]) - core.to_float_safe(xs.data[0])) / float(n - 1);
    }
    let total = core.to_float_safe(y.data[0]) + core.to_float_safe(y.data[n - 1]);
    let i = 1;
    while i < n - 1 {
        let w = 4.0;
        if i % 2 == 0 {
            w = 2.0;
        }
        total += w * core.to_float_safe(y.data[i]);
        i += 1;
    }
    return total * h / 3.0;
}

// ---------------------------------------------------------------------------
// root finding
// ---------------------------------------------------------------------------

/// Bisection root of f on [lo, hi] (f(lo) and f(hi) must have opposite signs).
public fn bisect(f, lo: float, hi: float, tol: float = 1.0e-10, max_iter: int = 200) -> float {
    let flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return lo;
    }
    if fhi == 0.0 {
        return hi;
    }
    let neg_lo = flo < 0.0;
    let neg_hi = fhi < 0.0;
    if neg_lo == neg_hi {
        throw "bisect: f(lo) and f(hi) must have opposite signs";
    }
    let a = lo;
    let b = hi;
    let it = 0;
    while it < max_iter {
        let mid = (a + b) / 2.0;
        let fm = f(mid);
        if fm == 0.0 {
            return mid;
        }
        if mf.m_abs(b - a) < tol {
            return mid;
        }
        let neg_m = fm < 0.0;
        if neg_m == neg_lo {
            a = mid;
        } else {
            b = mid;
        }
        it += 1;
    }
    return (a + b) / 2.0;
}

/// Newton's method with a numeric central-difference derivative.
public fn newton(f, x0: float, tol: float = 1.0e-10, max_iter: int = 100, h: float = 1.0e-7) -> float {
    let x = x0;
    let it = 0;
    while it < max_iter {
        let fx = f(x);
        if mf.m_abs(fx) < tol {
            return x;
        }
        let d = (f(x + h) - f(x - h)) / (2.0 * h);
        if d == 0.0 {
            throw "newton: zero derivative at x = " + string(x);
        }
        let next_x = x - fx / d;
        if mf.m_abs(next_x - x) < tol {
            return next_x;
        }
        x = next_x;
        it += 1;
    }
    throw "newton: no convergence in " + string(max_iter) + " iterations";
}

/// Secant method (two starting guesses).
public fn secant(f, x0: float, x1: float, tol: float = 1.0e-10, max_iter: int = 100) -> float {
    let it = 0;
    while it < max_iter {
        let f0 = f(x0);
        let f1 = f(x1);
        if mf.m_abs(f1) < tol {
            return x1;
        }
        if f1 == f0 {
            throw "secant: flat region at x = " + string(x1);
        }
        let x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        if mf.m_abs(x2 - x1) < tol {
            return x2;
        }
        x0 = x1;
        x1 = x2;
        it += 1;
    }
    throw "secant: no convergence in " + string(max_iter) + " iterations";
}

// ---------------------------------------------------------------------------
// ODE integration (scalar y)
// ---------------------------------------------------------------------------

/// Explicit Euler: dy/dt = f(t, y). Returns ok(map("t", NDArray, "y", NDArray)).
public fn euler(f, t0: float, y0: float, t1: float, steps: int) {
    if steps < 1 {
        throw "euler: steps must be >= 1";
    }
    let h = (t1 - t0) / float(steps);
    let ts = list();
    let ys = list();
    let t = t0;
    let y = y0;
    let i = 0;
    while i <= steps {
        ts.push(t);
        ys.push(y);
        if i == steps {
            break;
        }
        y = y + h * f(t, y);
        t = t + h;
        i += 1;
    }
    return ok(map(
        "t", new NDArray(list(len(ts)), ts, "float"),
        "y", new NDArray(list(len(ys)), ys, "float")
    ));
}

/// Classic Runge–Kutta 4 for scalar dy/dt = f(t, y).
public fn rk4(f, t0: float, y0: float, t1: float, steps: int) {
    if steps < 1 {
        throw "rk4: steps must be >= 1";
    }
    let h = (t1 - t0) / float(steps);
    let ts = list();
    let ys = list();
    let t = t0;
    let y = y0;
    let i = 0;
    while i <= steps {
        ts.push(t);
        ys.push(y);
        if i == steps {
            break;
        }
        let k1 = f(t, y);
        let k2 = f(t + h / 2.0, y + h * k1 / 2.0);
        let k3 = f(t + h / 2.0, y + h * k2 / 2.0);
        let k4 = f(t + h, y + h * k3);
        y = y + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        t = t + h;
        i += 1;
    }
    return ok(map(
        "t", new NDArray(list(len(ts)), ts, "float"),
        "y", new NDArray(list(len(ys)), ys, "float")
    ));
}

// ---------------------------------------------------------------------------
// interpolation
// ---------------------------------------------------------------------------

/// Linear interpolation of (x, y) at each point of xq; outside values clamp
/// to the endpoint values (numpy behavior).
public fn interp(xq, x, y) {
    core.check_array_pub("interp", xq);
    core.check_array_pub("interp", x);
    core.check_array_pub("interp", y);
    if len(x.shape) != 1 {
        if len(y.shape) != 1 {
            throw "interp: x and y must be 1-D";
        }
    }
    if len(x.shape) != 1 {
        throw "interp: x and y must be 1-D";
    }
    if len(y.shape) != 1 {
        throw "interp: x and y must be 1-D";
    }
    if x.shape[0] != y.shape[0] {
        throw "interp: x and y lengths differ";
    }
    let n = x.shape[0];
    if n == 0 {
        throw "interp: empty tables";
    }
    let data = list();
    let i = 0;
    while i < xq.shape[0] {
        let v = core.to_float_safe(xq.data[i]);
        if v <= core.to_float_safe(x.data[0]) {
            data.push(core.to_float_safe(y.data[0]));
            i += 1;
            continue;
        }
        if v >= core.to_float_safe(x.data[n - 1]) {
            data.push(core.to_float_safe(y.data[n - 1]));
            i += 1;
            continue;
        }
        // binary search for the bracketing interval
        let lo = 0;
        let hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if v >= core.to_float_safe(x.data[mid]) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x0 = core.to_float_safe(x.data[lo]);
        let x1 = core.to_float_safe(x.data[hi]);
        let y0 = core.to_float_safe(y.data[lo]);
        let y1 = core.to_float_safe(y.data[hi]);
        if x1 == x0 {
            data.push(y0);
        } else {
            data.push(y0 + (y1 - y0) * (v - x0) / (x1 - x0));
        }
        i += 1;
    }
    return new NDArray(list(xq.shape[0]), data, "float");
}

// ---------------------------------------------------------------------------
// polynomials (coefficients ordered high degree -> low, like numpy)
// ---------------------------------------------------------------------------

/// Evaluate a polynomial at x (scalar float or 1-D array).
public fn polyval(coeffs, x) {
    let c = coeffs;
    if not core.is_array(c) {
        c = core.array(coeffs, null);
    }
    if core.is_array(x) {
        if len(x.shape) != 1 {
            throw "polyval: x must be a scalar or 1-D array";
        }
        let data = list();
        let i = 0;
        while i < x.shape[0] {
            data.push(poly_at(c, core.to_float_safe(x.data[i])));
            i += 1;
        }
        return new NDArray(list(x.shape[0]), data, "float");
    }
    return poly_at(c, core.to_float_safe(x));
}

fn poly_at(c, x: float) -> float {
    let acc = 0.0;
    let i = 0;
    while i < len(c.data) {
        acc = acc * x + core.to_float_safe(c.data[i]);
        i += 1;
    }
    return acc;
}

/// Least-squares polynomial fit of degree `deg` (deg < number of points).
public fn polyfit(x, y, deg: int) {
    core.check_array_pub("polyfit", x);
    core.check_array_pub("polyfit", y);
    if len(x.shape) != 1 {
        if len(y.shape) != 1 {
            throw "polyfit: x and y must be 1-D";
        }
    }
    if len(x.shape) != 1 {
        throw "polyfit: x and y must be 1-D";
    }
    if len(y.shape) != 1 {
        throw "polyfit: x and y must be 1-D";
    }
    let n = x.shape[0];
    if y.shape[0] != n {
        throw "polyfit: x and y lengths differ";
    }
    if deg < 0 {
        throw "polyfit: degree must be >= 0";
    }
    if deg >= n {
        throw "polyfit: degree must be < number of points";
    }
    let k = deg + 1;
    // normal equations: (V^T V) c = V^T y, V[i][j] = x_i^j (low degree first)
    let ata = list();
    let z = 0;
    while z < k * k {
        ata.push(0.0);
        z += 1;
    }
    let aty = list();
    z = 0;
    while z < k {
        aty.push(0.0);
        z += 1;
    }
    let i = 0;
    while i < n {
        let xi = core.to_float_safe(x.data[i]);
        let yi = core.to_float_safe(y.data[i]);
        // powers of xi up to 2*deg
        let pw = list();
        let p = 1.0;
        let d = 0;
        while d < 2 * k - 1 {
            pw.push(p);
            p *= xi;
            d += 1;
        }
        let r = 0;
        while r < k {
            aty[r] += pw[r] * yi;
            let c = 0;
            while c < k {
                ata[r * k + c] += pw[r + c];
                c += 1;
            }
            r += 1;
        }
        i += 1;
    }
    let ata_arr = new NDArray(list(k, k), ata, "float");
    let aty_arr = new NDArray(list(k), aty, "float");
    let sol = la.solve(ata_arr, aty_arr);
    // numpy returns high-degree-first coefficients
    let data = list();
    let d2 = k - 1;
    while d2 >= 0 {
        data.push(sol.data[d2]);
        d2 -= 1;
    }
    return new NDArray(list(k), data, "float");
}

/// Derivative coefficients (high-degree-first convention).
public fn polyder(coeffs) {
    let c = coeffs;
    if not core.is_array(c) {
        c = core.array(coeffs, null);
    }
    let n = len(c.data);
    if n <= 1 {
        return new NDArray(list(0), list(), "float");
    }
    // leading coefficient (degree n-1) differentiates to zero
    let deg = n - 1;
    let data = list();
    let i = 0;
    while i < n - 1 {
        data.push(core.to_float_safe(c.data[i]) * float(deg - i));
        i += 1;
    }
    return new NDArray(list(n - 1), data, "float");
}

/// Antiderivative coefficients with integration constant k
/// (high-degree-first convention).
public fn polyint(coeffs, k: float = 0.0) {
    let c = coeffs;
    if not core.is_array(c) {
        c = core.array(coeffs, null);
    }
    let n = len(c.data);
    let data = list();
    if n == 0 {
        data.push(k);
        return new NDArray(list(1), data, "float");
    }
    let i = 0;
    while i < n {
        let deg = n - i;
        data.push(core.to_float_safe(c.data[i]) / float(deg));
        i += 1;
    }
    data.push(k);
    return new NDArray(list(n + 1), data, "float");
}

/// Roots of a linear or quadratic polynomial (high-degree-first).
/// Higher degrees throw (use bisect/newton on polyval instead).
public fn polyroots(coeffs) {
    let c = coeffs;
    if not core.is_array(c) {
        c = core.array(coeffs, null);
    }
    let n = len(c.data);
    // trim leading zeros
    let lead = 0;
    while lead < n {
        if core.to_float_safe(c.data[lead]) != 0.0 {
            break;
        }
        lead += 1;
    }
    let m = n - lead;
    if m <= 0 {
        return new NDArray(list(0), list(), "float");
    }
    if m == 1 {
        // constant: no roots (unless zero constant: infinitely many -> none)
        return new NDArray(list(0), list(), "float");
    }
    if m == 2 {
        let a = core.to_float_safe(c.data[lead]);
        let b = core.to_float_safe(c.data[lead + 1]);
        // a != 0 here (leading zeros were trimmed)
        return new NDArray(list(1), list(-b / a), "float");
    }
    if m == 3 {
        let a2 = core.to_float_safe(c.data[lead]);
        let b2 = core.to_float_safe(c.data[lead + 1]);
        let c2 = core.to_float_safe(c.data[lead + 2]);
        if a2 == 0.0 {
            // linear
            return new NDArray(list(1), list(-c2 / b2), "float");
        }
        let disc = b2 * b2 - 4.0 * a2 * c2;
        if disc < 0.0 {
            throw "polyroots: complex roots are not supported";
        }
        let sq = mf.m_sqrt(disc);
        let r1 = (-b2 + sq) / (2.0 * a2);
        let r2 = (-b2 - sq) / (2.0 * a2);
        return new NDArray(list(2), list(r1, r2), "float");
    }
    throw "polyroots: only degree <= 2 supported (use bisect/newton with polyval for higher degrees)";
}
