// core.mt — NDArray: landlord's multidimensional array engine.
//
// An NDArray stores a flat, row-major list of scalars plus a shape vector and
// a dtype tag ("float", "int" or "bool"). Everything else in the package
// (ops, linalg, stats, manip, numerics, dataframe) is built on this layout,
// mirroring numpy's ndarray model:
//
//   let a = ll.array(list(list(1, 2), list(3, 4)));   // 2x3? no — 2x2
//   ll.get2(a, 1, 0);                                  // -> 3
//   let b = a.reshape(list(4));
//
// Storage is row-major: element (i, j) lives at data[i * ncols + j].
//
// Only numeric dtypes are supported here — text belongs to Series/DataFrame
// (see dataframe.mt), exactly like numpy keeps strings in np.char/pandas.

import "format" as fmt;

public const LL_VERSION: string = "0.4.0";
public const PI: float = 3.14159265358979323846264338327950288;
public const TAU: float = 6.28318530717958647692528676655900577;
public const E: float = 2.71828182845904523536028747135266250;

// ---------------------------------------------------------------------------
// NDArray class
// ---------------------------------------------------------------------------

public class NDArray {
    public let shape: list;     // dimension sizes, e.g. list(2, 3)
    public let data: list;      // flat row-major element storage
    public let dtype: string;   // "float" | "int" | "bool"

    fn new(shape: list, data: list, dtype: string) {
        self.shape = shape;
        self.data = data;
        self.dtype = dtype;
    }

    /// Total element count.
    public fn size(self) -> int {
        let n = 1;
        let i = 0;
        while i < len(self.shape) {
            n *= self.shape[i];
            i += 1;
        }
        return n;
    }

    /// Number of dimensions.
    public fn ndim(self) -> int {
        return len(self.shape);
    }

    /// Row-major strides (in elements, not bytes).
    public fn strides(self) -> list {
        return compute_strides(self.shape);
    }

    /// The single element of a size-1 array.
    public fn item(self) {
        if self.size() != 1 {
            throw "item(): array has " + string(self.size()) + " elements (need exactly 1)";
        }
        return self.data[0];
    }

    /// Read an element by multi-index (negative indices wrap per axis).
    public fn at(self, idx: list) {
        return array_at(self, idx);
    }

    /// Write an element by multi-index (negative indices wrap per axis).
    public fn set_at(self, idx: list, v) {
        array_set(self, idx, v);
    }

    /// Fill every element with v (in place).
    public fn fill(self, v) {
        let coerced = coerce_one(v, self.dtype);
        let i = 0;
        while i < len(self.data) {
            self.data[i] = coerced;
            i += 1;
        }
    }

    /// Reshape into a new array (total size must match).
    public fn reshape(self, shape: list) {
        return array_reshape(self, shape);
    }

    /// Flatten to a fresh 1-D copy.
    public fn flatten(self) {
        return new NDArray(list(len(self.data)), copy_list(self.data), self.dtype);
    }

    /// 2-D transpose (rows <-> columns). General axis permutation: manip.transpose.
    public fn transpose(self) {
        return array_transpose2(self);
    }

    /// Deep copy.
    public fn copy(self) {
        return new NDArray(copy_list(self.shape), copy_list(self.data), self.dtype);
    }

    /// Nested-list rendering of the values.
    public fn to_list(self) {
        return array_to_list(self);
    }

    /// True for 1-D arrays.
    public fn is_vector(self) -> bool {
        return len(self.shape) == 1;
    }

    /// True for 2-D arrays.
    public fn is_matrix(self) -> bool {
        return len(self.shape) == 2;
    }

    /// numpy-style pretty printing with ellipsis for large arrays.
    public fn str(self, precision: int = 4) -> string {
        return array_str(self, precision);
    }
}

// ---------------------------------------------------------------------------
// type detection & low-level helpers
// ---------------------------------------------------------------------------

/// True when x is an NDArray instance.
///
/// Spid3r 1.5.5 changed `type_of(instance)` to return the class name instead
/// of the generic `"instance"`, which makes this check exact — and cheaper
/// than the old duck-typing probe, which cost one exception per scalar.
public fn is_array(x) -> bool {
    return type_of(x) == "NDArray";
}

/// Row-major strides for a shape.
public fn compute_strides(shape: list) -> list {
    let nd = len(shape);
    let strides = list();
    let i = 0;
    while i < nd {
        strides.push(0);
        i += 1;
    }
    let acc = 1;
    let k = nd - 1;
    while k >= 0 {
        strides[k] = acc;
        acc *= shape[k];
        k -= 1;
    }
    return strides;
}

/// Copy a list one element at a time (lists are reference types).
public fn copy_list(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

/// Coerce one scalar into the target dtype ("float"/"int"/"bool").
public fn coerce_one(v, dtype: string) {
    if v == null {
        throw "landlord arrays do not accept null elements (use nan() for missing floats)";
    }
    if dtype == "float" {
        let f = to_float_safe(v);
        return f;
    }
    if dtype == "int" {
        try {
            return int(v);
        } catch (_e) {
            throw "cannot coerce value into int dtype: " + string(v);
        }
    }
    if dtype == "bool" {
        return truthy(v);
    }
    throw "unknown dtype: " + dtype;
}

/// float() that never throws (nan() on failure).
public fn to_float_safe(v) -> float {
    if v == null {
        return nan();
    }
    if v == true {
        return 1.0;
    }
    if v == false {
        return 0.0;
    }
    try {
        return float(v);
    } catch (_e) {
        return nan();
    }
}

/// Spid3r truthiness that never throws.
public fn truthy(v) -> bool {
    if v == null {
        return false;
    }
    if v == true {
        return true;
    }
    if v == false {
        return false;
    }
    try {
        if type_of(v) == "string" {
            return len(v) > 0;
        }
        return float(v) != 0.0;
    } catch (_e) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// constructors
// ---------------------------------------------------------------------------

/// Create an NDArray from (possibly nested) lists.
///
/// dtype: optional "float" / "int" / "bool" override. When omitted the dtype
/// is inferred: any float -> "float", else all bool -> "bool", else "int".
/// Strings and nulls are rejected (use DataFrame for text).
public fn array(xs, dtype) {
    let shape = list();
    if not infer_shape(xs, shape, 0) {
        throw "array(): input is not rectangular (all rows at each level must have equal length)";
    }
    let info = infer_dtype(xs);
    if info == "mixed" {
        throw "array(): cannot mix strings with numeric elements";
    }
    let chosen = info;
    if chosen == "empty" {
        chosen = "float";
    }
    if dtype != null {
        chosen = dtype;
    }
    if chosen != "float" {
        if chosen != "int" {
            if chosen != "bool" {
                throw "array(): unknown dtype '" + string(dtype) + "' (use float/int/bool)";
            }
        }
    }
    let flat = list();
    flatten_into(xs, flat, chosen);
    return new NDArray(shape, flat, chosen);
}

/// Infer the rectangular shape of nested lists into `out`.
fn infer_shape(xs, out: list, depth: int) -> bool {
    if not is_list_val(xs) {
        return true;
    }
    if len(out) <= depth {
        out.push(len(xs));
    } else {
        if out[depth] != len(xs) {
            return false;
        }
    }
    if len(xs) == 0 {
        return true;
    }
    let i = 0;
    while i < len(xs) {
        if not infer_shape(xs[i], out, depth + 1) {
            return false;
        }
        i += 1;
    }
    return true;
}

fn is_list_val(x) -> bool {
    return type_of(x) == "list";
}

/// Infer dtype from leaf values: "float" | "int" | "bool" | "mixed" | "empty".
fn infer_dtype(xs) -> string {
    let saw_float = false;
    let saw_int = false;
    let saw_bool = false;
    let saw_bad = false;
    let n = scan_leaves(xs);
    let i = 0;
    while i < len(n) {
        let v = n[i];
        let t = type_of(v);
        if t == "float" {
            saw_float = true;
        } elif t == "int" {
            saw_int = true;
        } elif t == "bool" {
            saw_bool = true;
        } elif t == "null" {
            saw_bad = true;
        } else {
            saw_bad = true;
        }
        i += 1;
    }
    if saw_bad {
        return "mixed";
    }
    if len(n) == 0 {
        return "empty";
    }
    if saw_float {
        return "float";
    }
    if saw_int {
        return "int";
    }
    if saw_bool {
        return "bool";
    }
    return "empty";
}

/// Collect leaf scalars of nested lists (shallow scan, no deep copies).
fn scan_leaves(xs) -> list {
    let out = list();
    collect_leaves(xs, out);
    return out;
}

fn collect_leaves(xs, out: list) {
    if not is_list_val(xs) {
        out.push(xs);
        return;
    }
    let i = 0;
    while i < len(xs) {
        collect_leaves(xs[i], out);
        i += 1;
    }
}

/// Flatten nested lists into `out`, coercing every element to `dtype`.
fn flatten_into(xs, out: list, dtype: string) {
    if not is_list_val(xs) {
        out.push(coerce_one(xs, dtype));
        return;
    }
    let i = 0;
    while i < len(xs) {
        flatten_into(xs[i], out, dtype);
        i += 1;
    }
}

/// Array of zeros with the given shape (shape: list of ints, e.g. list(2, 3)).
public fn zeros(shape: list) {
    return filled(shape, 0.0, "float");
}

/// Array of ones with the given shape.
public fn ones(shape: list) {
    return filled(shape, 1.0, "float");
}

/// Array filled with a constant value.
public fn full(shape: list, v, dtype: string = "float") {
    return filled(shape, v, dtype);
}

fn filled(shape: list, v, dtype: string) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        if shape[i] < 0 {
            throw "zeros(): negative dimension in shape";
        }
        total *= shape[i];
        i += 1;
    }
    let coerced = coerce_one(v, dtype);
    let data = list();
    i = 0;
    while i < total {
        data.push(coerced);
        i += 1;
    }
    return new NDArray(copy_list(shape), data, dtype);
}

/// Square (or rectangular) identity matrix.
public fn eye(n: int, m) {
    let cols = n;
    if m != null {
        cols = m;
    }
    let data = list();
    let zero = 0.0;
    let one = 1.0;
    let i = 0;
    while i < n {
        let j = 0;
        while j < cols {
            if i == j {
                data.push(one);
            } else {
                data.push(zero);
            }
            j += 1;
        }
        i += 1;
    }
    return new NDArray(list(n, cols), data, "float");
}

/// Half-open range [start, stop) with a step. All-int inputs yield an int
/// array; any float input yields a float array.
public fn arange(start, stop, step) {
    let s = step;
    if s == null {
        s = 1;
    }
    if s == 0 {
        throw "arange(): step must not be zero";
    }
    let all_int = type_of(start) == "int" and type_of(stop) == "int" and type_of(s) == "int";
    let data = list();
    if s > 0 {
        let v = start;
        while v < stop {
            data.push(v);
            v += s;
        }
    } else {
        let v = start;
        while v > stop {
            data.push(v);
            v += s;
        }
    }
    let dt = "float";
    if all_int {
        dt = "int";
    }
    return new NDArray(list(len(data)), data, dt);
}

/// `num` evenly spaced samples over [start, stop] (endpoint included by
/// default). Always produces a float array.
public fn linspace(start: float, stop: float, num: int, endpoint: bool = true) {
    if num < 0 {
        throw "linspace(): num must be >= 0";
    }
    let data = list();
    if num == 0 {
        return new NDArray(list(0), data, "float");
    }
    if num == 1 {
        data.push(float(start));
        return new NDArray(list(1), data, "float");
    }
    let step = 0.0;
    if endpoint {
        step = (stop - start) / float(num - 1);
    } else {
        step = (stop - start) / float(num);
    }
    let i = 0;
    while i < num {
        data.push(start + step * float(i));
        i += 1;
    }
    return new NDArray(list(num), data, "float");
}

/// log-spaced samples over [start, stop] in log10 space (numpy logspace).
public fn logspace(start: float, stop: float, num: int, endpoint: bool = true) {
    let pows = linspace(start, stop, num, endpoint);
    let data = list();
    let i = 0;
    while i < len(pows.data) {
        data.push(pow(10.0, pows.data[i]));
        i += 1;
    }
    return new NDArray(list(len(data)), data, "float");
}

/// zeros with the shape and dtype of `a`.
public fn zeros_like(a) {
    check_array("zeros_like", a);
    return filled(a.shape, 0, a.dtype);
}

/// ones with the shape and dtype of `a`.
public fn ones_like(a) {
    check_array("ones_like", a);
    return filled(a.shape, 1, a.dtype);
}

/// constant-filled with the shape and dtype of `a`.
public fn full_like(a, v) {
    check_array("full_like", a);
    return filled(a.shape, v, a.dtype);
}

/// Deep copy of an array.
public fn copy(a) {
    check_array("copy", a);
    return a.copy();
}

/// Change the dtype of an array (float->int truncates, anything->bool uses
/// nonzero truthiness, numbers->float is exact).
public fn astype(a, dtype: string) {
    check_array("astype", a);
    if dtype == a.dtype {
        return a.copy();
    }
    if dtype != "float" {
        if dtype != "int" {
            if dtype != "bool" {
                throw "astype(): unknown dtype '" + dtype + "' (use float/int/bool)";
            }
        }
    }
    let data = list();
    let i = 0;
    while i < len(a.data) {
        data.push(coerce_one(a.data[i], dtype));
        i += 1;
    }
    return new NDArray(copy_list(a.shape), data, dtype);
}

// ---------------------------------------------------------------------------
// indexing
// ---------------------------------------------------------------------------

fn check_array(who: string, a) {
    if not is_array(a) {
        throw who + ": expected an NDArray, got " + type_name_of(a);
    }
}

fn type_name_of(x) -> string {
    let t = type_of(x);
    if t == "null" {
        return "null";
    }
    return t;
}

/// Normalized (non-negative) index list + bounds validation.
fn norm_indices(a, idx: list) -> list {
    let nd = len(a.shape);
    if len(idx) != nd {
        throw "index expects " + string(nd) + " indices, got " + string(len(idx));
    }
    let out = list();
    let i = 0;
    while i < nd {
        let ix = idx[i];
        if type_of(ix) != "int" {
            throw "index expects integer indices, got " + type_of(ix);
        }
        let dim = a.shape[i];
        let v = ix;
        if v < 0 {
            v += dim;
        }
        if v < 0 {
            throw "index " + string(ix) + " is out of bounds for axis " + string(i) + " with size " + string(dim);
        }
        if v >= dim {
            throw "index " + string(ix) + " is out of bounds for axis " + string(i) + " with size " + string(dim);
        }
        out.push(v);
        i += 1;
    }
    return out;
}

/// Read an element by multi-index.
public fn array_at(a, idx: list) {
    check_array("at", a);
    let norm = norm_indices(a, idx);
    let strides = compute_strides(a.shape);
    return a.data[ravel_index(norm, strides)];
}

/// Write an element by multi-index.
public fn array_set(a, idx: list, v) {
    check_array("set", a);
    let norm = norm_indices(a, idx);
    let strides = compute_strides(a.shape);
    a.data[ravel_index(norm, strides)] = coerce_one(v, a.dtype);
}

/// 1-D element read (negative index wraps).
public fn get1(a, i: int) {
    check_array("get1", a);
    if len(a.shape) != 1 {
        throw "get1(): array is not 1-D (shape has " + string(len(a.shape)) + " dimensions)";
    }
    let n = a.shape[0];
    let v = i;
    if v < 0 {
        v += n;
    }
    if v < 0 {
        throw "get1(): index out of bounds (" + string(i) + " of " + string(n) + ")";
    }
    if v >= n {
        throw "get1(): index out of bounds (" + string(i) + " of " + string(n) + ")";
    }
    return a.data[v];
}

/// 1-D element write (negative index wraps).
public fn set1(a, i: int, v) {
    check_array("set1", a);
    if len(a.shape) != 1 {
        throw "set1(): array is not 1-D";
    }
    let n = a.shape[0];
    let w = i;
    if w < 0 {
        w += n;
    }
    if w < 0 {
        throw "set1(): index out of bounds";
    }
    if w >= n {
        throw "set1(): index out of bounds";
    }
    a.data[w] = coerce_one(v, a.dtype);
}

/// 2-D element read.
public fn get2(a, i: int, j: int) {
    return array_at(a, list(i, j));
}

/// 2-D element write.
public fn set2(a, i: int, j: int, v) {
    array_set(a, list(i, j), v);
}

/// Copy row `i` of a 2-D array as a fresh 1-D array.
public fn row(a, i: int) {
    check_array("row", a);
    if len(a.shape) != 2 {
        throw "row(): array is not 2-D";
    }
    let cols = a.shape[1];
    let base = i * cols;
    let data = list();
    let j = 0;
    while j < cols {
        data.push(a.data[base + j]);
        j += 1;
    }
    return new NDArray(list(cols), data, a.dtype);
}

/// Copy column `j` of a 2-D array as a fresh 1-D array.
public fn col(a, j: int) {
    check_array("col", a);
    if len(a.shape) != 2 {
        throw "col(): array is not 2-D";
    }
    let rows_n = a.shape[0];
    let cols = a.shape[1];
    if j < 0 {
        j += cols;
    }
    if j < 0 {
        throw "col(): index out of bounds";
    }
    if j >= cols {
        throw "col(): index out of bounds";
    }
    let data = list();
    let i = 0;
    while i < rows_n {
        data.push(a.data[i * cols + j]);
        i += 1;
    }
    return new NDArray(list(rows_n), data, a.dtype);
}

fn ravel_index(idx: list, strides: list) -> int {
    let off = 0;
    let i = 0;
    while i < len(idx) {
        off += idx[i] * strides[i];
        i += 1;
    }
    return off;
}

fn array_reshape(a, shape: list) {
    let total = 1;
    let i = 0;
    while i < len(shape) {
        if shape[i] < 0 {
            throw "reshape(): negative dimension";
        }
        total *= shape[i];
        i += 1;
    }
    if total != a.size() {
        throw "reshape(): cannot reshape " + shape_str(a.shape) + " (size " + string(a.size()) + ") into " + shape_str(shape) + " (size " + string(total) + ")";
    }
    return new NDArray(copy_list(shape), copy_list(a.data), a.dtype);
}

fn array_transpose2(a) {
    if len(a.shape) != 2 {
        throw "transpose(): 2-D transpose needs a matrix, got shape " + shape_str(a.shape);
    }
    let rows_n = a.shape[0];
    let cols = a.shape[1];
    let data = list();
    let j = 0;
    while j < cols {
        let i = 0;
        while i < rows_n {
            data.push(a.data[i * cols + j]);
            i += 1;
        }
        j += 1;
    }
    return new NDArray(list(cols, rows_n), data, a.dtype);
}

fn array_to_list(a) {
    if len(a.shape) == 0 {
        return a.data[0];
    }
    return build_nested(a.data, a.shape, 0, 0);
}

// Build nested lists for data[offset ...] at a given nesting depth.
fn build_nested(data: list, shape: list, depth: int, offset: int) {
    if depth == len(shape) - 1 {
        let out = list();
        let i = 0;
        while i < shape[depth] {
            out.push(data[offset + i]);
            i += 1;
        }
        return out;
    }
    let out = list();
    let stride = 1;
    let k = depth + 1;
    while k < len(shape) {
        stride *= shape[k];
        k += 1;
    }
    let i = 0;
    while i < shape[depth] {
        out.push(build_nested(data, shape, depth + 1, offset + i * stride));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// shape queries & rendering
// ---------------------------------------------------------------------------

/// The shape of an array (fresh copy).
public fn shape_of(a) {
    check_array("shape_of", a);
    return copy_list(a.shape);
}

/// Total element count of an array.
public fn size_of(a) -> int {
    check_array("size_of", a);
    return a.size();
}

/// Number of dimensions of an array.
public fn ndim_of(a) -> int {
    check_array("ndim_of", a);
    return len(a.shape);
}

/// dtype tag of an array.
public fn dtype_of(a) -> string {
    check_array("dtype_of", a);
    return a.dtype;
}

/// Public validation helper for sibling modules (throws when not an NDArray).
public fn check_array_pub(who: string, a) {
    check_array(who, a);
}

/// numpy-like dtype promotion: bool -> int -> float.
public fn promote_dt(dt1: string, dt2: string) -> string {
    if dt1 == "float" {
        return "float";
    }
    if dt2 == "float" {
        return "float";
    }
    if dt1 == "int" {
        return "int";
    }
    if dt2 == "int" {
        return "int";
    }
    return "bool";
}

/// True when both arrays have identical shapes.
public fn same_shape(a, b) -> bool {
    if not is_array(a) {
        if not is_array(b) {
            return true;
        }
    }
    if not is_array(a) {
        return false;
    }
    if not is_array(b) {
        return false;
    }
    if len(a.shape) != len(b.shape) {
        return false;
    }
    let i = 0;
    while i < len(a.shape) {
        if a.shape[i] != b.shape[i] {
            return false;
        }
        i += 1;
    }
    return true;
}

/// "(2, 3)" style shape rendering.
public fn shape_str(shape: list) -> string {
    let out = "(";
    let i = 0;
    while i < len(shape) {
        if i > 0 {
            out = out + ", ";
        }
        out = out + string(shape[i]);
        i += 1;
    }
    if len(shape) == 1 {
        out = out + ",";
    }
    return out + ")";
}

// ---------------------------------------------------------------------------
// pretty printing (numpy-style, with ellipsis caps)
// ---------------------------------------------------------------------------

public const PRINT_MAX_ITEMS: int = 40;   // per 1-D display line
public const PRINT_MAX_ROWS: int = 20;    // rows per 2-D block

/// numpy-style array rendering. Floats use `precision` decimals (trailing
/// zeros trimmed to one decimal place), ints render bare, bools as
/// true/false. Large arrays are capped with "..." exactly like numpy.
public fn array_str(a, precision: int = 4) -> string {
    check_array("str", a);
    if a.size() == 0 {
        return "[]";
    }
    if len(a.shape) == 0 {
        return scalar_str(a.data[0], a.dtype, precision);
    }
    let lines = list();
    render_block(a.data, a.shape, 0, 0, a.dtype, precision, 0, lines);
    return lines.join("\n");
}

fn scalar_str(v, dtype: string, precision: int) -> string {
    if dtype == "bool" {
        if truthy(v) {
            return "true";
        }
        return "false";
    }
    if dtype == "int" {
        return string(v);
    }
    return trim_cell(v, precision);
}

fn trim_cell(v: float, precision: int) -> string {
    if is_nan(v) {
        return "nan";
    }
    if v == inf() {
        return "inf";
    }
    if v == -inf() {
        return "-inf";
    }
    return fmt.trim_float(fmt.fmt_float(v, precision));
}

fn spaces(n: int) -> string {
    if n <= 0 {
        return "";
    }
    return fmt.rep(" ", n);
}

// Remove leading spaces from a rendered sub-block's first line so a parent
// block can re-indent it (the sub's own "[" is kept).
fn strip_lead(s: string) -> string {
    let i = 0;
    while i < len(s) {
        if s.slice(i, i + 1) != " " {
            break;
        }
        i += 1;
    }
    return s.slice(i, len(s));
}

// Render the sub-block rooted at (depth, offset). `ind` is the absolute
// column where this block's opening bracket sits. Lines carry their own
// indentation — nothing is re-indented downstream.
fn render_block(data: list, shape: list, depth: int, offset: int, dtype: string, precision: int, ind: int, lines: list) {
    let nd = len(shape);
    if depth == nd - 1 {
        lines.push(spaces(ind) + render_1d(data, shape[depth], offset, dtype, precision, null));
        return;
    }
    // rows of a 2-D block share column widths so cells align vertically
    if depth == nd - 2 {
        let widths = row_widths(data, shape, offset, dtype, precision);
        let k2 = depth + 1;
        let stride2 = shape[depth + 1];
        let dim2 = shape[depth];
        let head2 = 0;
        let tail2 = 0;
        if dim2 > PRINT_MAX_ROWS {
            head2 = PRINT_MAX_ROWS / 2;
            tail2 = PRINT_MAX_ROWS - head2;
        }
        let sub_ind2 = ind + 1;
        let i2 = 0;
        while i2 < dim2 {
            if dim2 > PRINT_MAX_ROWS {
                if i2 == head2 {
                    lines.push(spaces(sub_ind2) + "...");
                    i2 = dim2 - tail2;
                    continue;
                }
            }
            let row_line = strip_lead(render_1d(data, stride2, offset + i2 * stride2, dtype, precision, widths));
            if i2 == 0 {
                lines.push(spaces(ind) + "[" + row_line);
            } else {
                lines.push(spaces(sub_ind2) + row_line);
            }
            i2 += 1;
        }
        let last_i2 = len(lines) - 1;
        lines[last_i2] = lines[last_i2] + "]";
        return;
    }
    let stride = 1;
    let k = depth + 1;
    while k < nd {
        stride *= shape[k];
        k += 1;
    }
    let dim = shape[depth];
    let head = 0;
    let tail = 0;
    if dim > PRINT_MAX_ROWS {
        head = PRINT_MAX_ROWS / 2;
        tail = PRINT_MAX_ROWS - head;
    }
    let sub_ind = ind + 1;
    let i = 0;
    while i < dim {
        if dim > PRINT_MAX_ROWS {
            if i == head {
                lines.push(spaces(sub_ind) + "...");
                i = dim - tail;
                continue;
            }
        }
        let sub = list();
        render_block(data, shape, depth + 1, offset + i * stride, dtype, precision, sub_ind, sub);
        if i == 0 {
            // this block's "[" opens right before the sub-block's own "["
            lines.push(spaces(ind) + "[" + strip_lead(sub[0]));
        } else {
            // subsequent elements sit at the sub-element column, re-indented
            lines.push(spaces(sub_ind) + strip_lead(sub[0]));
        }
        let j = 1;
        while j < len(sub) {
            lines.push(sub[j]);
            j += 1;
        }
        i += 1;
    }
    // close this block's bracket on the final rendered line
    let last_i = len(lines) - 1;
    lines[last_i] = lines[last_i] + "]";
}

// Number of leading/trailing cells shown when a row exceeds PRINT_MAX_ITEMS.
fn display_head(n: int) -> int {
    if n > PRINT_MAX_ITEMS {
        return PRINT_MAX_ITEMS / 2;
    }
    return n;
}

fn display_tail(n: int) -> int {
    if n > PRINT_MAX_ITEMS {
        return PRINT_MAX_ITEMS - PRINT_MAX_ITEMS / 2;
    }
    return 0;
}

// Collect the display cells of one row: scalar strings plus a "..." marker
// in the middle when the row is capped.
fn row_cells(data: list, n: int, offset: int, dtype: string, precision: int) -> list {
    let head = display_head(n);
    let tail = display_tail(n);
    let cells = list();
    let i = 0;
    while i < n {
        if n > PRINT_MAX_ITEMS {
            if i == head {
                cells.push("...");
                i = n - tail;
                continue;
            }
        }
        cells.push(scalar_str(data[offset + i], dtype, precision));
        i += 1;
    }
    return cells;
}

// Column widths (over shown cells) for a 2-D block so all rows align.
fn row_widths(data: list, shape: list, base: int, dtype: string, precision: int) -> list {
    let n = shape[len(shape) - 1];
    let rows_n = shape[len(shape) - 2];
    let widths = list();
    let r = 0;
    while r < rows_n {
        let cells = row_cells(data, n, base + r * n, dtype, precision);
        let c = 0;
        while c < len(cells) {
            let w = len(cells[c]);
            if c >= len(widths) {
                widths.push(w);
            } else {
                if w > widths[c] {
                    widths[c] = w;
                }
            }
            c += 1;
        }
        r += 1;
    }
    return widths;
}

// Render one row (last axis) with pre-computed cell widths (null = local).
fn render_1d(data: list, n: int, offset: int, dtype: string, precision: int, widths) -> string {
    let cells = row_cells(data, n, offset, dtype, precision);
    let widths_local = widths;
    if widths_local == null {
        widths_local = list();
        let c = 0;
        while c < len(cells) {
            widths_local.push(len(cells[c]));
            c += 1;
        }
    }
    let out = "[";
    let c = 0;
    while c < len(cells) {
        if c > 0 {
            out = out + ", ";
        }
        out = out + fmt.pad_l(cells[c], widths_local[c]);
        c += 1;
    }
    return out + "]";
}

// ---------------------------------------------------------------------------
// dtype introspection
// ---------------------------------------------------------------------------

/// Machine limits for the float dtype.
public fn finfo(dtype = null) {
    let d = dtype;
    if d == null {
        d = "float";
    }
    if d != "float" {
        throw "finfo: only the float dtype exists (got " + string(d) + ")";
    }
    return map(
        "dtype", "float",
        "bits", 64,
        "eps", 2.220446049250313e-16,
        "max", 1.7976931348623157e308,
        "min", -1.7976931348623157e308,
        "tiny", 2.2250738585072014e-308
    );
}

/// Machine limits for the int dtype.
public fn iinfo(dtype = null) {
    let d = dtype;
    if d == null {
        d = "int";
    }
    if d != "int" {
        throw "iinfo: only the int dtype exists (got " + string(d) + ")";
    }
    return map(
        "dtype", "int",
        "bits", 64,
        "max", 9223372036854775807,
        "min", -9223372036854775807 - 1
    );
}

fn dtype_rank(dtype: string) -> int {
    if dtype == "bool" {
        return 1;
    }
    if dtype == "int" {
        return 2;
    }
    if dtype == "float" {
        return 3;
    }
    return 3;
}

/// The dtype that results from combining two arrays or dtype names.
public fn result_type(a, b) {
    let da = a;
    if is_array(a) {
        da = a.dtype;
    }
    let db = b;
    if is_array(b) {
        db = b.dtype;
    }
    da = string(da);
    db = string(db);
    if dtype_rank(da) >= dtype_rank(db) {
        return da;
    }
    return db;
}

/// True when values of `a` can be represented by dtype `b` without loss.
public fn can_cast(a, b) -> bool {
    let da = a;
    if is_array(a) {
        da = a.dtype;
    }
    let db = b;
    if is_array(b) {
        db = b.dtype;
    }
    da = string(da);
    db = string(db);
    if da == db {
        return true;
    }
    return dtype_rank(db) > dtype_rank(da);
}
