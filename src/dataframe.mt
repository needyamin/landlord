// dataframe.mt — Pandas-style Series & DataFrame for landlord.
//
// A DataFrame stores columns as ordered lists (col_names + cols map), so
// column order is insertion-stable and lookups are O(1). Row labels live in
// `index` and survive filtering/sorting like pandas.
//
// Columns may hold floats, ints, strings, bools and null (missing). Numeric
// reductions skip nulls; joins/groupbys/describe/to_csv round-trip through
// this module.

import "core" as core;
import "format" as fmt;
import "stats" as st;
import "rand" as rnd;
import { NDArray } from "core";

public const DF_VERSION: string = "0.4.0";
public const PRINT_MAX_DF_ROWS: int = 20;

// ---------------------------------------------------------------------------
// dtype inference helpers
// ---------------------------------------------------------------------------

fn infer_col_dtype(values: list) -> string {
    let saw_float = false;
    let saw_int = false;
    let saw_bool = false;
    let saw_str = false;
    let saw_null = false;
    let i = 0;
    while i < len(values) {
        let v = values[i];
        if v == null {
            saw_null = true;
        } else {
            let t = type_of(v);
            if t == "float" {
                saw_float = true;
            } elif t == "int" {
                saw_int = true;
            } elif t == "bool" {
                saw_bool = true;
            } else {
                saw_str = true;
            }
        }
        i += 1;
    }
    if saw_str {
        return "string";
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
    if saw_null {
        return "mixed";
    }
    return "mixed";
}

// ---------------------------------------------------------------------------
// Series
// ---------------------------------------------------------------------------

/// Create a named 1-D column.
public fn series(name: string, values: list) {
    return new Series(name, values, null);
}

public class Series {
    public let name: string;
    public let values: list;
    public let dtype: string;

    fn new(col_name: string, values: list, dtype) {
        self.name = col_name;
        self.values = values;
        let dt = dtype;
        if dt == null {
            dt = infer_col_dtype(values);
        }
        self.dtype = dt;
    }

    public fn len(self) -> int {
        return len(self.values);
    }

    public fn get(self, i: int) {
        let n = len(self.values);
        let ix = i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            throw "Series.get: index out of range";
        }
        if ix >= n {
            throw "Series.get: index out of range";
        }
        return self.values[ix];
    }

    public fn isna(self, i: int) -> bool {
        let v = self.get(i);
        if v == null {
            return true;
        }
        if self.dtype == "float" {
            if is_nan(v) {
                return true;
            }
        }
        return false;
    }

    public fn head(self, n: int = 5) {
        return new Series(self.name, slice_list(self.values, 0, n), self.dtype);
    }

    public fn tail(self, n: int = 5) {
        let m = len(self.values);
        let start = m - n;
        if start < 0 {
            start = 0;
        }
        return new Series(self.name, slice_list(self.values, start, m), self.dtype);
    }

    public fn fill_na(self, value) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let v = self.values[i];
            if v == null {
                out.push(value);
            } elif self.dtype == "float" {
                if is_nan(v) {
                    out.push(value);
                } else {
                    out.push(v);
                }
            } else {
                out.push(v);
            }
            i += 1;
        }
        return new Series(self.name, out, self.dtype);
    }

    public fn to_list(self) -> list {
        return core.copy_list(self.values);
    }

    public fn map(self, fn_1) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            out.push(fn_1(self.values[i]));
            i += 1;
        }
        return new Series(self.name, out, null);
    }

    /// Keep values where fn_1(v) is truthy.
    public fn filter(self, fn_1) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let v = self.values[i];
            if core.truthy(fn_1(v)) {
                out.push(v);
            }
            i += 1;
        }
        return new Series(self.name, out, null);
    }

    public fn sorted_by_value(self, descending: bool = false) {
        let pairs = list();
        let i = 0;
        while i < len(self.values) {
            pairs.push(list(self.values[i], i));
            i += 1;
        }
        let desc = descending;
        let sp = pairs.sorted_by(fn(p, q) {
            return cmp_any(p[0], q[0], desc, p[1], q[1]);
        });
        let out = list();
        let i2 = 0;
        while i2 < len(sp) {
            out.push(sp[i2][0]);
            i2 += 1;
        }
        return new Series(self.name, out, self.dtype);
    }

    /// Distinct values (first-seen order).
    public fn unique(self) -> list {
        let seen = map();
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let k = value_key(self.values[i]);
            if not seen.has(k) {
                seen.set(k, true);
                out.push(self.values[i]);
            }
            i += 1;
        }
        return out;
    }

    /// ok(map("values", list, "counts", list)) in first-seen order.
    public fn value_counts(self) {
        let seen = map();
        let vals = list();
        let counts = list();
        let i = 0;
        while i < len(self.values) {
            let k = value_key(self.values[i]);
            if seen.has(k) {
                let ix = seen[k];
                counts[ix] = counts[ix] + 1;
            } else {
                seen.set(k, len(vals));
                vals.push(self.values[i]);
                counts.push(1);
            }
            i += 1;
        }
        return ok(map("values", vals, "counts", counts));
    }

    // numeric reductions (null/nan skipped; empty -> null)
    public fn sum(self) {
        return num_reduce(self, 1);
    }

    public fn mean(self) {
        return num_reduce(self, 2);
    }

    public fn min(self) {
        return num_reduce(self, 3);
    }

    public fn max(self) {
        return num_reduce(self, 4);
    }

    public fn std(self, ddof: int = 1) {
        let nums = numeric_values(self);
        if len(nums) == 0 {
            return null;
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        return st.std(arr, ddof);
    }

    public fn str(self, precision: int = 4) -> string {
        let shown = list();
        let n = len(self.values);
        let cap = 30;
        let i = 0;
        while i < n {
            if i == cap {
                if n > cap + 3 {
                    shown.push("...");
                    i = n - 3;
                    continue;
                }
            }
            shown.push(df_val(self.values[i], precision, "NA"));
            i += 1;
        }
        let head_line = "Series '" + self.name + "' (" + self.dtype + ", " + string(n) + " values)";
        return head_line + "\n" + shown.join(", ");
    }

    /// Deep copy of the column.
    public fn copy(self) {
        return new Series(self.name, core.copy_list(self.values), self.dtype);
    }

    /// Average ranks (1-based, ties share the mean rank). Nulls stay null.
    public fn rank(self, descending: bool = false) {
        let n = len(self.values);
        let order = list();
        let i = 0;
        while i < n {
            order.push(i);
            i += 1;
        }
        let desc = descending;
        let sorted = order.sorted_by(fn(a, b) {
            return cmp_any(self.values[a], self.values[b], desc, a, b);
        });
        let out = list();
        i = 0;
        while i < n {
            out.push(null);
            i += 1;
        }
        let k = 0;
        while k < n {
            let start = k;
            let v = self.values[sorted[k]];
            let j = k + 1;
            while j < n {
                if cmp_any_raw(self.values[sorted[j]], v) != 0 {
                    break;
                }
                j += 1;
            }
            // ranks start+1 .. j share the average
            let avg = float(start + j + 1) / 2.0;
            let r = start;
            while r < j {
                out[sorted[r]] = avg;
                r += 1;
            }
            k = j;
        }
        // nulls are not ranked
        i = 0;
        while i < n {
            if self.values[i] == null {
                out[i] = null;
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }

    /// Rolling window aggregate. agg: "mean" | "sum" | "min" | "max" | "std".
    /// The first window-1 entries are null (pandas default, no min_periods).
    public fn rolling(self, window: int, agg: string = "mean") {
        if window <= 0 {
            throw "rolling: window must be positive";
        }
        let n = len(self.values);
        let vals = list();
        let i = 0;
        while i < n {
            let v = self.values[i];
            if v == null {
                vals.push(null);
            } elif type_of(v) == "float" {
                if is_nan(v) {
                    vals.push(null);
                } else {
                    vals.push(v);
                }
            } elif type_of(v) == "int" {
                vals.push(float(v));
            } elif type_of(v) == "bool" {
                if v {
                    vals.push(1.0);
                } else {
                    vals.push(0.0);
                }
            } else {
                vals.push(null);
            }
            i += 1;
        }
        let out = list();
        i = 0;
        while i < n {
            if i < window - 1 {
                out.push(null);
            } else {
                let buf = list();
                let j = i - window + 1;
                let bad = false;
                while j <= i {
                    let v = vals[j];
                    if v == null {
                        bad = true;
                    } else {
                        buf.push(v);
                    }
                    j += 1;
                }
                if bad {
                    out.push(null);
                } else {
                    out.push(agg_window(buf, agg));
                }
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }
}

fn agg_window(buf: list, agg: string) -> float {
    let arr = new NDArray(list(len(buf)), core.copy_list(buf), "float");
    if agg == "mean" {
        return st.mean(arr, null);
    }
    if agg == "sum" {
        return st.sum(arr, null);
    }
    if agg == "min" {
        return st.min(arr, null);
    }
    if agg == "max" {
        return st.max(arr, null);
    }
    if agg == "std" {
        return st.std(arr, 1);
    }
    throw "rolling: unknown agg '" + agg + "' (mean/sum/min/max/std)";
}

fn num_reduce(s, mode: int) {
    let nums = numeric_values(s);
    if len(nums) == 0 {
        return null;
    }
    let arr = new NDArray(list(len(nums)), nums, "float");
    if mode == 1 {
        return st.sum(arr, null);
    }
    if mode == 2 {
        return st.mean(arr, null);
    }
    if mode == 3 {
        return st.min(arr, null);
    }
    return st.max(arr, null);
}

fn numeric_values(s) {
    let out = list();
    let i = 0;
    while i < len(s.values) {
        let v = s.values[i];
        if v == null {
            i += 1;
            continue;
        }
        if s.dtype == "float" {
            if is_nan(v) {
                i += 1;
                continue;
            }
        }
        if type_of(v) == "float" {
            out.push(v);
        } elif type_of(v) == "int" {
            out.push(float(v));
        } elif type_of(v) == "bool" {
            if v {
                out.push(1.0);
            } else {
                out.push(0.0);
            }
        }
        i += 1;
    }
    return out;
}

fn slice_list(xs: list, start: int, end: int) -> list {
    let out = list();
    let i = start;
    while i < end {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

fn value_key(v) -> string {
    if v == null {
        return "\u{0}null";
    }
    let t = type_of(v);
    if t == "float" {
        if is_nan(v) {
            return "\u{0}nan";
        }
        return "\u{0}f" + string(v);
    }
    if t == "int" {
        return "\u{0}i" + string(v);
    }
    if t == "bool" {
        if v {
            return "\u{0}btrue";
        }
        return "\u{0}bfalse";
    }
    return "\u{0}s" + string(v);
}

/// Comparison for any two scalar values (numbers numerically, strings
/// lexically, booleans false < true, null first).
fn cmp_any(x, y, desc: bool, ix: int, iy: int) -> int {
    let r = cmp_any_raw(x, y);
    if r != 0 {
        if desc {
            return -r;
        }
        return r;
    }
    if ix < iy {
        return -1;
    }
    if ix > iy {
        return 1;
    }
    return 0;
}

fn cmp_any_raw(x, y) -> int {
    if x == null {
        if y == null {
            return 0;
        }
        return -1;
    }
    if y == null {
        return 1;
    }
    let tx = type_of(x);
    let ty = type_of(y);
    let x_num = tx == "float" or tx == "int";
    let y_num = ty == "float" or ty == "int";
    if x_num {
        if y_num {
            let xf = float(x);
            let yf = float(y);
            if xf < yf {
                return -1;
            }
            if xf > yf {
                return 1;
            }
            return 0;
        }
        return -1;
    }
    if y_num {
        return 1;
    }
    if tx == "string" {
        if ty == "string" {
            let sx = string(x);
            let sy = string(y);
            if sx < sy {
                return -1;
            }
            if sx > sy {
                return 1;
            }
            return 0;
        }
        return -1;
    }
    // bools
    let bx = 0;
    if x == true {
        bx = 1;
    }
    let by = 0;
    if y == true {
        by = 1;
    }
    if bx < by {
        return -1;
    }
    if bx > by {
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// DataFrame
// ---------------------------------------------------------------------------

/// Build a DataFrame from a map of column name -> values list (insertion
/// order of map keys is preserved) or from (headers, rows).
public fn dataframe(source) {
    let names = list();
    let cols = map();
    let n = -1;
    if type_of(source) == "map" {
        let ks = source.keys();
        let i = 0;
        while i < len(ks) {
            let name = string(ks[i]);
            let vals = source[name];
            if type_of(vals) != "list" {
                throw "dataframe: column '" + name + "' must be a list";
            }
            if n < 0 {
                n = len(vals);
            } else {
                if len(vals) != n {
                    throw "dataframe: column '" + name + "' has " + string(len(vals)) + " values, expected " + string(n);
                }
            }
            names.push(name);
            cols.set(name, core.copy_list(vals));
            i += 1;
        }
    } else {
        // (headers, rows)
        let headers = source[0];
        let rows = source[1];
        let i = 0;
        while i < len(headers) {
            let name = string(headers[i]);
            names.push(name);
            cols.set(name, list());
            i += 1;
        }
        if n < 0 {
            n = len(rows);
        }
        let r = 0;
        while r < len(rows) {
            let row = rows[r];
            if len(row) != len(headers) {
                throw "dataframe: row " + string(r) + " has " + string(len(row)) + " fields, expected " + string(len(headers));
            }
            let c = 0;
            while c < len(headers) {
                cols[string(headers[c])].push(row[c]);
                c += 1;
            }
            r += 1;
        }
    }
    let index = list();
    let i2 = 0;
    while i2 < n {
        index.push(i2);
        i2 += 1;
    }
    return new DataFrame(names, cols, index);
}

/// DataFrame from CSV with automatic type inference.
public fn read_csv_df(path: string) {
    let res = read_csv(path);
    if res.is_err() {
        return res;
    }
    let data = res.unwrap();
    let headers = data["headers"];
    let rows = data["rows"];
    // coerce text cells into typed values
    let typed = list();
    let r = 0;
    while r < len(rows) {
        let row = rows[r];
        let trow = list();
        let c = 0;
        while c < len(row) {
            trow.push(csv_cell(row[c]));
            c += 1;
        }
        typed.push(trow);
        r += 1;
    }
    return ok(dataframe(list(headers, typed)));
}

/// "" -> null, int-looking -> int, float-looking -> float, true/false -> bool.
fn csv_cell(s) {
    if s == null {
        return null;
    }
    let t = string(s).trim();
    if len(t) == 0 {
        return null;
    }
    if t == "true" {
        return true;
    }
    if t == "false" {
        return false;
    }
    if t == "nan" {
        return nan();
    }
    if t == "inf" {
        return inf();
    }
    if t == "-inf" {
        return -inf();
    }
    try {
        return int(t);
    } catch (_e) {}
    try {
        return float(t);
    } catch (_e) {}
    return string(s);
}

/// Composite join key of one row over the given key columns.
fn join_keys(df, keys: list, row_i: int) -> string {
    let parts = list();
    let k = 0;
    while k < len(keys) {
        parts.push(value_key(df.cols[keys[k]][row_i]));
        k += 1;
    }
    return parts.join("\u{1}");
}

/// Distinct values of a column, sorted with the package's total order.
fn unique_values(vals: list) -> list {
    let seen = map();
    let out = list();
    let i = 0;
    while i < len(vals) {
        let k = value_key(vals[i]);
        if not seen.has(k) {
            seen.set(k, true);
            out.push(vals[i]);
        }
        i += 1;
    }
    return out.sorted_by(fn(a, b) {
        return cmp_any_raw(a, b);
    });
}

/// Aggregate a bucket of values by name (mean/sum/count/min/max/median).
fn aggregate_values(vals: list, agg: string) {
    if agg == "count" {
        return len(vals);
    }
    let nums = list();
    let i = 0;
    while i < len(vals) {
        let v = vals[i];
        if v != null {
            if type_of(v) == "float" {
                if not is_nan(v) {
                    nums.push(v);
                }
            } elif type_of(v) == "int" {
                nums.push(float(v));
            } elif type_of(v) == "bool" {
                if v {
                    nums.push(1.0);
                } else {
                    nums.push(0.0);
                }
            }
        }
        i += 1;
    }
    if len(nums) == 0 {
        return null;
    }
    let arr = new NDArray(list(len(nums)), nums, "float");
    if agg == "mean" {
        return st.mean(arr, null);
    }
    if agg == "sum" {
        return st.sum(arr, null);
    }
    if agg == "min" {
        return st.min(arr, null);
    }
    if agg == "max" {
        return st.max(arr, null);
    }
    if agg == "median" {
        return st.median(arr);
    }
    throw "pivot_table: unknown agg '" + agg + "' (mean/sum/count/min/max/median)";
}

public class DataFrame {
    public let col_names: list;
    public let cols: map;
    public let index: list;

    fn new(names: list, cols: map, index: list) {
        self.col_names = names;
        self.cols = cols;
        self.index = index;
    }

    /// Deep copy: every column gets its own list, so in-place edits
    /// (set_col, assign, drop_col, rename_col) cannot leak into the original.
    public fn copy(self) {
        let cols = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            cols.set(name, core.copy_list(self.cols[name]));
            c += 1;
        }
        return new DataFrame(core.copy_list(self.col_names), cols, core.copy_list(self.index));
    }

    public fn row_count(self) -> int {
        return len(self.index);
    }

    public fn col_count(self) -> int {
        return len(self.col_names);
    }

    public fn shape(self) -> list {
        return list(self.row_count(), self.col_count());
    }

    public fn has_col(self, name: string) -> bool {
        return self.cols.has(name);
    }

    /// Column as a Series.
    public fn col(self, name: string) {
        if not self.cols.has(name) {
            throw "DataFrame: no column named '" + name + "'";
        }
        return new Series(name, self.cols[name], null);
    }

    /// Add or replace a column with a list or Series.
    public fn set_col(self, name: string, values) {
        let vals = values;
        if type_of(vals) == "instance" {
            vals = vals.to_list();
        }
        if type_of(vals) != "list" {
            throw "set_col: values must be a list or Series";
        }
        if len(vals) != self.row_count() {
            throw "set_col: expected " + string(self.row_count()) + " values, got " + string(len(vals));
        }
        if not self.cols.has(name) {
            self.col_names.push(name);
        }
        self.cols.set(name, core.copy_list(vals));
        return self;
    }

    /// Compute a new column from each row map: fn(row_map) -> value.
    public fn assign(self, name: string, fn_1) {
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            vals.push(fn_1(self.irow(i)));
            i += 1;
        }
        return self.set_col(name, vals);
    }

    public fn drop_col(self, name: string) {
        if not self.cols.has(name) {
            throw "drop_col: no column named '" + name + "'";
        }
        self.cols.remove(name);
        let names = list();
        let i = 0;
        while i < len(self.col_names) {
            if self.col_names[i] != name {
                names.push(self.col_names[i]);
            }
            i += 1;
        }
        self.col_names = names;
        return self;
    }

    public fn rename_col(self, old_name: string, new_name: string) {
        if not self.cols.has(old_name) {
            throw "rename_col: no column named '" + old_name + "'";
        }
        if self.cols.has(new_name) {
            throw "rename_col: column '" + new_name + "' already exists";
        }
        let vals = self.cols[old_name];
        self.cols.remove(old_name);
        self.cols.set(new_name, vals);
        let i = 0;
        while i < len(self.col_names) {
            if self.col_names[i] == old_name {
                self.col_names[i] = new_name;
            }
            i += 1;
        }
        return self;
    }

    /// Value at (row position, column name).
    public fn at(self, row_i: int, col_name: string) {
        if not self.cols.has(col_name) {
            throw "at: no column named '" + col_name + "'";
        }
        let n = self.row_count();
        let ix = row_i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            if ix >= n {
                throw "at: row index out of range";
            }
        }
        if ix >= n {
            throw "at: row index out of range";
        }
        return self.cols[col_name][ix];
    }

    /// Row as a map {column: value}.
    public fn irow(self, row_i: int) -> map {
        let n = self.row_count();
        let ix = row_i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            if ix >= n {
                throw "irow: row index out of range";
            }
        }
        if ix >= n {
            throw "irow: row index out of range";
        }
        let row = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            row.set(name, self.cols[name][ix]);
            c += 1;
        }
        return row;
    }

    /// All rows as list of maps.
    public fn rows(self) -> list {
        let out = list();
        let i = 0;
        while i < self.row_count() {
            out.push(self.irow(i));
            i += 1;
        }
        return out;
    }

    /// Raw row values (list of lists, column order).
    public fn row_values(self) -> list {
        let out = list();
        let i = 0;
        while i < self.row_count() {
            let row = list();
            let c = 0;
            while c < len(self.col_names) {
                row.push(self.cols[self.col_names[c]][i]);
                c += 1;
            }
            out.push(row);
            i += 1;
        }
        return out;
    }

    public fn head(self, n: int = 5) {
        return self.take(0, n);
    }

    public fn tail(self, n: int = 5) {
        let m = self.row_count();
        return self.take(m - n, m);
    }

    fn take(self, start: int, end: int) {
        let m = self.row_count();
        let s = start;
        let e = end;
        if s < 0 {
            s = 0;
        }
        if e > m {
            e = m;
        }
        if s > e {
            s = e;
        }
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            let name = names[c];
            cols.set(name, slice_list(self.cols[name], s, e));
            c += 1;
        }
        let index = slice_list(self.index, s, e);
        return new DataFrame(names, cols, index);
    }

    /// Keep rows where fn_1(row_map) is truthy. Index labels are preserved.
    public fn filter_rows(self, fn_1) {
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let i = 0;
        while i < self.row_count() {
            if core.truthy(fn_1(self.irow(i))) {
                let c2 = 0;
                while c2 < len(names) {
                    cols[names[c2]].push(self.cols[names[c2]][i]);
                    c2 += 1;
                }
                index.push(self.index[i]);
            }
            i += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Keep rows where column `col` is truthy / true.
    public fn query(self, col_name: string) {
        return self.filter_rows(fn(row) {
            return core.truthy(row[col_name]);
        });
    }

    /// Sort rows by column values (stable). Index labels follow their rows.
    public fn sort_values(self, col_name: string, descending: bool = false) {
        if not self.cols.has(col_name) {
            throw "sort_values: no column named '" + col_name + "'";
        }
        let pairs = list();
        let i = 0;
        while i < self.row_count() {
            pairs.push(list(self.cols[col_name][i], i));
            i += 1;
        }
        let desc = descending;
        let sp = pairs.sorted_by(fn(p, q) {
            return cmp_any(p[0], q[0], desc, p[1], q[1]);
        });
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let r = 0;
        while r < len(sp) {
            let src = sp[r][1];
            let c2 = 0;
            while c2 < len(names) {
                cols[names[c2]].push(self.cols[names[c2]][src]);
                c2 += 1;
            }
            index.push(self.index[src]);
            r += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// New frame with the given columns only.
    public fn select_cols(self, names: list) {
        let out_names = list();
        let cols = map();
        let i = 0;
        while i < len(names) {
            let name = string(names[i]);
            if not self.cols.has(name) {
                throw "select_cols: no column named '" + name + "'";
            }
            out_names.push(name);
            cols.set(name, core.copy_list(self.cols[name]));
            i += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Drop rows where any column is null/nan (or only the given columns).
    public fn drop_na(self, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                let name = string(subset[i]);
                if not self.cols.has(name) {
                    throw "drop_na: no column named '" + name + "'";
                }
                names.push(name);
                i += 1;
            }
        }
        return self.filter_rows(fn(row) {
            let keep = true;
            let c = 0;
            while c < len(names) {
                let v = row[names[c]];
                if v == null {
                    keep = false;
                } elif is_nan_checked(v) {
                    keep = false;
                }
                c += 1;
            }
            return keep;
        });
    }

    /// Replace null/nan in the given columns (all columns when subset null).
    public fn fill_na(self, value, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                names.push(string(subset[i]));
                i += 1;
            }
        }
        let out_names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(out_names) {
            let name = out_names[c];
            let is_target = false;
            let k = 0;
            while k < len(names) {
                if names[k] == name {
                    is_target = true;
                }
                k += 1;
            }
            if is_target {
                let vals = list();
                let i2 = 0;
                while i2 < self.row_count() {
                    let v = self.cols[name][i2];
                    if v == null {
                        vals.push(value);
                    } elif is_nan_checked(v) {
                        vals.push(value);
                    } else {
                        vals.push(v);
                    }
                    i2 += 1;
                }
                cols.set(name, vals);
            } else {
                cols.set(name, core.copy_list(self.cols[name]));
            }
            c += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Boolean missing-mask frame (one bool column per column).
    public fn is_na(self) {
        let out_names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(out_names) {
            let name = out_names[c];
            let vals = list();
            let i = 0;
            while i < self.row_count() {
                let v = self.cols[name][i];
                if v == null {
                    vals.push(true);
                } elif is_nan_checked(v) {
                    vals.push(true);
                } else {
                    vals.push(false);
                }
                i += 1;
            }
            cols.set(name, vals);
            c += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Group rows by a column and aggregate with fn(row_map) per group
    /// (rows of the group feed fn; fn returns one value). Returns a frame
    /// with the group key plus one column per agg entry.
    public fn groupby(self, col_name: string, aggs: map) {
        if not self.cols.has(col_name) {
            throw "groupby: no column named '" + col_name + "'";
        }
        let groups = map();   // key -> list of row indices
        let key_order = list();
        let i = 0;
        while i < self.row_count() {
            let k = value_key(self.cols[col_name][i]);
            if groups.has(k) {
                groups[k].push(i);
            } else {
                groups.set(k, list(i));
                key_order.push(k);
            }
            i += 1;
        }
        // sort groups by key value for deterministic output
        let sorted_keys = key_order.sorted_by(fn(a, b) {
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        let out_names = list(col_name);
        let agg_names = aggs.keys();
        let a = 0;
        while a < len(agg_names) {
            out_names.push(string(agg_names[a]));
            a += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let g = 0;
        while g < len(sorted_keys) {
            let k = sorted_keys[g];
            let idxs = groups[k];
            // key column: original value of the first row in the group
            out_cols[col_name].push(self.cols[col_name][idxs[0]]);
            let a2 = 0;
            while a2 < len(agg_names) {
                let agg_name = string(agg_names[a2]);
                let fn_1 = aggs[agg_name];
                // collect the input rows for this group
                let rows_in = list();
                let r = 0;
                while r < len(idxs) {
                    rows_in.push(self.irow(idxs[r]));
                    r += 1;
                }
                out_cols[agg_name].push(fn_1(rows_in));
                a2 += 1;
            }
            g += 1;
        }
        let index = list();
        let i2 = 0;
        while i2 < len(sorted_keys) {
            index.push(i2);
            i2 += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Value counts of a column as a frame (value, count).
    public fn value_counts(self, col_name: string) {
        let s = self.col(col_name);
        let res = s.value_counts();
        if res.is_err() {
            return res;
        }
        let vc = res.unwrap();
        return dataframe(map(
            "value", vc["values"],
            "count", vc["counts"]
        ));
    }

    /// Distinct values of a column (first-seen order).
    public fn unique(self, col_name: string) -> list {
        return self.col(col_name).unique();
    }

    /// Hash join with another frame on a shared key column.
    /// how: "inner" (default) | "left" | "outer".
    public fn join(self, other, on: string, how: string = "inner") {
        if not self.cols.has(on) {
            throw "join: left frame has no column '" + on + "'";
        }
        if not other.cols.has(on) {
            throw "join: right frame has no column '" + on + "'";
        }
        let mode = how;
        if mode == "" {
            mode = "inner";
        }
        if mode != "inner" {
            if mode != "left" {
                if mode != "outer" {
                    throw "join: how must be inner/left/outer";
                }
            }
        }
        // right-side lookup: key -> list of row positions
        let lookup = map();
        let j = 0;
        while j < other.row_count() {
            let k = value_key(other.cols[on][j]);
            if lookup.has(k) {
                lookup[k].push(j);
            } else {
                lookup.set(k, list(j));
            }
            j += 1;
        }
        // right columns carried over (skip the shared key)
        let right_names = list();
        let r = 0;
        while r < len(other.col_names) {
            let name = other.col_names[r];
            if name != on {
                right_names.push(name);
            }
            r += 1;
        }
        let out_names = list();
        let lc = 0;
        while lc < len(self.col_names) {
            out_names.push(self.col_names[lc]);
            lc += 1;
        }
        let rc = 0;
        while rc < len(right_names) {
            out_names.push(right_names[rc]);
            rc += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let index = list();
        let seen_right = map();
        // walk left rows
        let i = 0;
        while i < self.row_count() {
            let k = value_key(self.cols[on][i]);
            let matched = false;
            if lookup.has(k) {
                let mates = lookup[k];
                let m = 0;
                while m < len(mates) {
                    let src = mates[m];
                    append_joined(self, other, i, src, right_names, out_cols);
                    index.push(len(index));
                    seen_right.set(k, true);
                    matched = true;
                    m += 1;
                }
            }
            if not matched {
                if mode != "inner" {
                    // left row with null-filled right columns
                    let lc2 = 0;
                    while lc2 < len(self.col_names) {
                        out_cols[self.col_names[lc2]].push(self.cols[self.col_names[lc2]][i]);
                        lc2 += 1;
                    }
                    let rc2 = 0;
                    while rc2 < len(right_names) {
                        out_cols[right_names[rc2]].push(null);
                        rc2 += 1;
                    }
                    index.push(len(index));
                }
            }
            i += 1;
        }
        if mode == "outer" {
            // right rows with no left match
            let j2 = 0;
            while j2 < other.row_count() {
                let k2 = value_key(other.cols[on][j2]);
                if not seen_right.has(k2) {
                    let lc3 = 0;
                    while lc3 < len(self.col_names) {
                        if self.col_names[lc3] == on {
                            out_cols[on].push(other.cols[on][j2]);
                        } else {
                            out_cols[self.col_names[lc3]].push(null);
                        }
                        lc3 += 1;
                    }
                    let rc3 = 0;
                    while rc3 < len(right_names) {
                        out_cols[right_names[rc3]].push(other.cols[right_names[rc3]][j2]);
                        rc3 += 1;
                    }
                    index.push(len(index));
                }
                j2 += 1;
            }
        }
        let out_index = list();
        let z = 0;
        while z < len(index) {
            out_index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, out_index);
    }

    /// Append another frame's rows (same columns required).
    public fn concat_rows(self, other) {
        let c = 0;
        while c < len(other.col_names) {
            if not self.cols.has(other.col_names[c]) {
                throw "concat_rows: right frame column '" + other.col_names[c] + "' missing on the left";
            }
            c += 1;
        }
        let c2 = 0;
        while c2 < len(self.col_names) {
            if not other.cols.has(self.col_names[c2]) {
                throw "concat_rows: left frame column '" + self.col_names[c2] + "' missing on the right";
            }
            c2 += 1;
        }
        let names = core.copy_list(self.col_names);
        let cols = map();
        c = 0;
        while c < len(names) {
            let merged = core.copy_list(self.cols[names[c]]);
            let extra = other.cols[names[c]];
            let i = 0;
            while i < len(extra) {
                merged.push(extra[i]);
                i += 1;
            }
            cols.set(names[c], merged);
            c += 1;
        }
        let index = list();
        let total = self.row_count() + other.row_count();
        let i2 = 0;
        while i2 < total {
            index.push(i2);
            i2 += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Summary statistics of numeric columns.
    ///
    /// One ROW per statistic, one COLUMN per numeric column, plus a leading
    /// "statistic" label column so the output is self-describing (the old
    /// layout had eight anonymous rows). Missing values are skipped.
    public fn describe(self) {
        let names = list("statistic");
        let data_cols = map();
        data_cols.set("statistic", list("count", "mean", "std", "min", "25%", "50%", "75%", "max"));
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let nums = numeric_values(self.col(name));
            if len(nums) > 0 {
                let arr = new NDArray(list(len(nums)), nums, "float");
                names.push(name);
                data_cols.set(name, list(
                    len(nums),
                    st.mean(arr, null),
                    st.std(arr, 1),
                    st.min(arr, null),
                    st.percentile(arr, 25.0),
                    st.percentile(arr, 50.0),
                    st.percentile(arr, 75.0),
                    st.max(arr, null)
                ));
            }
            c += 1;
        }
        let index = list();
        let i = 0;
        while i < 8 {
            index.push(i);
            i += 1;
        }
        return new DataFrame(names, data_cols, index);
    }

    /// Column dtype / missing-value summary as text.
    public fn info(self) -> string {
        let lines = list();
        lines.push("columns: " + string(self.col_count()) + "   rows: " + string(self.row_count()));
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let vals = self.cols[name];
            let nulls = 0;
            let i = 0;
            while i < len(vals) {
                if vals[i] == null {
                    nulls += 1;
                } elif is_nan_checked(vals[i]) {
                    nulls += 1;
                }
                i += 1;
            }
            lines.push("  " + fmt.pad_r(name, 16) + " " + fmt.pad_r(infer_col_dtype(vals), 8) + " non-null " + string(len(vals) - nulls) + "/" + string(len(vals)));
            c += 1;
        }
        return lines.join("\n");
    }

    /// Shift a column by `periods` rows (positive = downwards), null-filled.
    public fn shift(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "shift: no column named '" + col_name + "'";
        }
        let n = self.row_count();
        let vals = list();
        let i = 0;
        while i < n {
            let src = i - periods;
            if src < 0 {
                vals.push(null);
            } elif src >= n {
                vals.push(null);
            } else {
                vals.push(self.cols[col_name][src]);
            }
            i += 1;
        }
        return new Series(col_name, vals, null);
    }

    /// Period-over-period fractional change of a column.
    public fn pct_change(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "pct_change: no column named '" + col_name + "'";
        }
        let prev = self.shift(col_name, periods).values;
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let cur = self.cols[col_name][i];
            let old = prev[i];
            if cur == null {
                vals.push(null);
            } elif old == null {
                vals.push(null);
            } else {
                let c = fmt.to_float_or(cur, nan());
                let o = fmt.to_float_or(old, nan());
                if is_nan(c) {
                    vals.push(null);
                } elif is_nan(o) {
                    vals.push(null);
                } elif o == 0.0 {
                    vals.push(null);
                } else {
                    vals.push(c / o - 1.0);
                }
            }
            i += 1;
        }
        return new Series(col_name, vals, "float");
    }

    /// Period-over-period difference of a column (x_t - x_{t-periods}).
    public fn diff_col(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "diff_col: no column named '" + col_name + "'";
        }
        let prev = self.shift(col_name, periods).values;
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let cur = self.cols[col_name][i];
            let old = prev[i];
            if cur == null {
                vals.push(null);
            } elif old == null {
                vals.push(null);
            } else {
                let c = fmt.to_float_or(cur, nan());
                let o = fmt.to_float_or(old, nan());
                if is_nan(c) {
                    vals.push(null);
                } elif is_nan(o) {
                    vals.push(null);
                } else {
                    vals.push(c - o);
                }
            }
            i += 1;
        }
        return new Series(col_name, vals, "float");
    }

    /// Sort by several columns at once (stable; ties keep row order).
    public fn sort_by(self, keys: list, descending: bool = false) {
        if len(keys) == 0 {
            throw "sort_by: at least one key column is required";
        }
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(string(keys[k])) {
                throw "sort_by: no column named '" + string(keys[k]) + "'";
            }
            k += 1;
        }
        let positions = list();
        let i = 0;
        while i < self.row_count() {
            positions.push(i);
            i += 1;
        }
        let desc = descending;
        let sorted = positions.sorted_by(fn(a, b) {
            let kk = 0;
            while kk < len(keys) {
                let name = string(keys[kk]);
                let r = cmp_any_raw(self.cols[name][a], self.cols[name][b]);
                if r != 0 {
                    if desc {
                        return -r;
                    }
                    return r;
                }
                kk += 1;
            }
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        return self.take_rows(sorted);
    }

    /// Group by one or more key columns and aggregate.
    /// `aggs` maps output name -> fn(rows). Key columns keep their values.
    public fn groupby_multi(self, keys: list, aggs: map) {
        if len(keys) == 0 {
            throw "groupby_multi: at least one key column is required";
        }
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(string(keys[k])) {
                throw "groupby_multi: no column named '" + string(keys[k]) + "'";
            }
            k += 1;
        }
        let groups = map();
        let key_order = list();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            if groups.has(kk) {
                groups[kk].push(i);
            } else {
                groups.set(kk, list(i));
                key_order.push(kk);
            }
            i += 1;
        }
        let sorted_keys = key_order.sorted_by(fn(a, b) {
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        let out_names = list();
        k = 0;
        while k < len(keys) {
            out_names.push(string(keys[k]));
            k += 1;
        }
        let agg_names = aggs.keys();
        let a = 0;
        while a < len(agg_names) {
            out_names.push(string(agg_names[a]));
            a += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let g = 0;
        while g < len(sorted_keys) {
            let kk2 = sorted_keys[g];
            let idxs = groups[kk2];
            let first = idxs[0];
            k = 0;
            while k < len(keys) {
                let name = string(keys[k]);
                out_cols[name].push(self.cols[name][first]);
                k += 1;
            }
            let a2 = 0;
            while a2 < len(agg_names) {
                let agg_name = string(agg_names[a2]);
                let fn_1 = aggs[agg_name];
                let rows_in = list();
                let r = 0;
                while r < len(idxs) {
                    rows_in.push(self.irow(idxs[r]));
                    r += 1;
                }
                out_cols[agg_name].push(fn_1(rows_in));
                a2 += 1;
            }
            g += 1;
        }
        let index = list();
        let z = 0;
        while z < len(sorted_keys) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Bin a numeric column into `bins` equal-width buckets (0-based ids).
    public fn cut(self, col_name: string, bins: int) {
        if not self.cols.has(col_name) {
            throw "cut: no column named '" + col_name + "'";
        }
        if bins <= 0 {
            throw "cut: bins must be positive";
        }
        let nums = numeric_values(self.col(col_name));
        if len(nums) == 0 {
            return err("cut: column has no numeric values");
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        let lo = st.min(arr, null);
        let hi = st.max(arr, null);
        let width = (hi - lo) / float(bins);
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let v = fmt.to_float_or(self.cols[col_name][i], nan());
            if is_nan(v) {
                vals.push(null);
            } elif width == 0.0 {
                vals.push(0);
            } else {
                let b = int((v - lo) / width);
                if b < 0 {
                    b = 0;
                }
                if b >= bins {
                    b = bins - 1;
                }
                vals.push(b);
            }
            i += 1;
        }
        return new Series(col_name, vals, "int");
    }

    /// Quantile binning into `q` equal-frequency buckets (0-based ids).
    public fn qcut(self, col_name: string, q: int) {
        if not self.cols.has(col_name) {
            throw "qcut: no column named '" + col_name + "'";
        }
        if q <= 0 {
            throw "qcut: q must be positive";
        }
        let nums = numeric_values(self.col(col_name));
        if len(nums) == 0 {
            return err("qcut: column has no numeric values");
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        let edges = list();
        let i = 0;
        while i < q {
            edges.push(st.percentile(arr, 100.0 * float(i) / float(q)));
            i += 1;
        }
        let vals = list();
        i = 0;
        while i < self.row_count() {
            let v = fmt.to_float_or(self.cols[col_name][i], nan());
            if is_nan(v) {
                vals.push(null);
            } else {
                let b = 0;
                let e = 1;
                while e < q {
                    if v >= edges[e] {
                        b = e;
                    }
                    e += 1;
                }
                vals.push(b);
            }
            i += 1;
        }
        return new Series(col_name, vals, "int");
    }

    /// Random row sample (without replacement unless `replace` is true).
    public fn sample(self, n: int, seed: int = 0, replace: bool = false) {
        let rows = self.row_count();
        if n <= 0 {
            throw "sample: n must be positive";
        }
        if replace {
            if rows == 0 {
                return err("sample: cannot sample from an empty frame");
            }
        } else {
            if n > rows {
                return err("sample: cannot draw " + string(n) + " rows from " + string(rows) + " without replacement");
            }
        }
        let saved = rnd.get_state();
        rnd.set_seed(seed);
        let picks = list();
        if replace {
            let i = 0;
            while i < n {
                picks.push(rnd.randint(0, rows - 1));
                i += 1;
            }
        } else {
            let perm = rnd.permutation(rows);
            let i = 0;
            while i < n {
                picks.push(perm.data[i]);
                i += 1;
            }
        }
        rnd.set_state(saved);
        return ok(self.take_rows(picks));
    }

    /// Merge with another frame on one or more key columns.
    /// `on` may be a column name or a list of names. how: "inner" | "left" | "outer".
    /// Colliding non-key columns from the right frame get a "_right" suffix.
    public fn merge(self, other, on, how: string = "inner") {
        let keys = list();
        if type_of(on) == "list" {
            let i = 0;
            while i < len(on) {
                keys.push(string(on[i]));
                i += 1;
            }
        } else {
            keys.push(string(on));
        }
        if len(keys) == 0 {
            throw "merge: at least one key column is required";
        }
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(keys[k]) {
                throw "merge: left frame has no column '" + keys[k] + "'";
            }
            if not other.cols.has(keys[k]) {
                throw "merge: right frame has no column '" + keys[k] + "'";
            }
            k += 1;
        }
        let mode = how;
        if mode == "" {
            mode = "inner";
        }
        if mode != "inner" {
            if mode != "left" {
                if mode != "outer" {
                    throw "merge: how must be inner/left/outer";
                }
            }
        }
        let lookup = map();
        let j = 0;
        while j < other.row_count() {
            let kk = join_keys(other, keys, j);
            if lookup.has(kk) {
                lookup[kk].push(j);
            } else {
                lookup.set(kk, list(j));
            }
            j += 1;
        }
        // right-side payload columns (skip keys), suffix on collision
        let right_names = list();
        let right_src = list();
        let r = 0;
        while r < len(other.col_names) {
            let name = other.col_names[r];
            let is_key = false;
            let k2 = 0;
            while k2 < len(keys) {
                if keys[k2] == name {
                    is_key = true;
                }
                k2 += 1;
            }
            if not is_key {
                right_src.push(name);
                if self.cols.has(name) {
                    right_names.push(name + "_right");
                } else {
                    right_names.push(name);
                }
            }
            r += 1;
        }
        let out_names = core.copy_list(self.col_names);
        r = 0;
        while r < len(right_names) {
            out_names.push(right_names[r]);
            r += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let seen = map();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            let matched = false;
            if lookup.has(kk) {
                let mates = lookup[kk];
                let m = 0;
                while m < len(mates) {
                    let src = mates[m];
                    let lc = 0;
                    while lc < len(self.col_names) {
                        out_cols[self.col_names[lc]].push(self.cols[self.col_names[lc]][i]);
                        lc += 1;
                    }
                    let rc = 0;
                    while rc < len(right_names) {
                        out_cols[right_names[rc]].push(other.cols[right_src[rc]][src]);
                        rc += 1;
                    }
                    matched = true;
                    m += 1;
                }
                seen.set(kk, true);
            }
            if not matched {
                if mode != "inner" {
                    let lc2 = 0;
                    while lc2 < len(self.col_names) {
                        out_cols[self.col_names[lc2]].push(self.cols[self.col_names[lc2]][i]);
                        lc2 += 1;
                    }
                    let rc2 = 0;
                    while rc2 < len(right_names) {
                        out_cols[right_names[rc2]].push(null);
                        rc2 += 1;
                    }
                }
            }
            i += 1;
        }
        if mode == "outer" {
            let j2 = 0;
            while j2 < other.row_count() {
                let kk2 = join_keys(other, keys, j2);
                if not seen.has(kk2) {
                    let lc3 = 0;
                    while lc3 < len(self.col_names) {
                        let name = self.col_names[lc3];
                        let is_key = false;
                        let k3 = 0;
                        while k3 < len(keys) {
                            if keys[k3] == name {
                                is_key = true;
                            }
                            k3 += 1;
                        }
                        if is_key {
                            out_cols[name].push(other.cols[name][j2]);
                        } else {
                            out_cols[name].push(null);
                        }
                        lc3 += 1;
                    }
                    let rc3 = 0;
                    while rc3 < len(right_names) {
                        out_cols[right_names[rc3]].push(other.cols[right_src[rc3]][j2]);
                        rc3 += 1;
                    }
                }
                j2 += 1;
            }
        }
        let index = list();
        let z = 0;
        while z < len(out_cols[out_names[0]]) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Pivot long data into a matrix: one row per `index_col` value, one column
    /// per `columns_col` value, cells aggregated from `values_col`.
    /// agg: "mean" (default) | "sum" | "count" | "min" | "max" | "median".
    public fn pivot_table(self, index_col: string, columns_col: string, values_col: string, agg: string = "mean") {
        if not self.cols.has(index_col) {
            throw "pivot_table: no column named '" + index_col + "'";
        }
        if not self.cols.has(columns_col) {
            throw "pivot_table: no column named '" + columns_col + "'";
        }
        if not self.cols.has(values_col) {
            throw "pivot_table: no column named '" + values_col + "'";
        }
        let row_vals = unique_values(self.cols[index_col]);
        let col_vals = unique_values(self.cols[columns_col]);
        // bucket values by (row, col) key
        let buckets = map();
        let i = 0;
        while i < self.row_count() {
            let rk = value_key(self.cols[index_col][i]);
            let ck = value_key(self.cols[columns_col][i]);
            let bk = rk + "\u{1}" + ck;
            if buckets.has(bk) {
                buckets[bk].push(self.cols[values_col][i]);
            } else {
                buckets.set(bk, list(self.cols[values_col][i]));
            }
            i += 1;
        }
        let out_names = list(index_col);
        let c = 0;
        while c < len(col_vals) {
            out_names.push(string(col_vals[c]));
            c += 1;
        }
        let out_cols = map();
        c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let r = 0;
        while r < len(row_vals) {
            out_cols[index_col].push(row_vals[r]);
            let rk2 = value_key(row_vals[r]);
            let c2 = 0;
            while c2 < len(col_vals) {
                let bk2 = rk2 + "\u{1}" + value_key(col_vals[c2]);
                if buckets.has(bk2) {
                    out_cols[string(col_vals[c2])].push(aggregate_values(buckets[bk2], agg));
                } else {
                    out_cols[string(col_vals[c2])].push(null);
                }
                c2 += 1;
            }
            r += 1;
        }
        let index = list();
        let z = 0;
        while z < len(row_vals) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Keep the first occurrence of each distinct row (optionally only over
    /// the given columns).
    public fn drop_duplicates(self, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                let name = string(subset[i]);
                if not self.cols.has(name) {
                    throw "drop_duplicates: no column named '" + name + "'";
                }
                names.push(name);
                i += 1;
            }
        }
        let seen = map();
        let keep = list();
        let r = 0;
        while r < self.row_count() {
            let k = join_keys(self, names, r);
            if not seen.has(k) {
                seen.set(k, true);
                keep.push(r);
            }
            r += 1;
        }
        return self.take_rows(keep);
    }

    /// Rows of the n largest values in `col_name` (stable).
    public fn nlargest(self, col_name: string, n: int) {
        return self.sort_values(col_name, true).head(n);
    }

    /// Rows of the n smallest values in `col_name` (stable).
    public fn nsmallest(self, col_name: string, n: int) {
        return self.sort_values(col_name, false).head(n);
    }

    /// Rolling aggregate of one column, aligned to the frame's rows.
    public fn rolling(self, col_name: string, window: int, agg: string = "mean") {
        return self.col(col_name).rolling(window, agg);
    }

    /// Apply a function to every value of one column -> new Series.
    public fn apply_col(self, col_name: string, fn_1) {
        if not self.cols.has(col_name) {
            throw "apply_col: no column named '" + col_name + "'";
        }
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            vals.push(fn_1(self.cols[col_name][i]));
            i += 1;
        }
        return new Series(col_name, vals, null);
    }

    /// Pearson correlation matrix over the numeric columns.
    public fn corr(self) {
        let names = list();
        let series = list();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let nums = numeric_values(self.col(name));
            if len(nums) > 0 {
                if len(nums) == self.row_count() {
                    names.push(name);
                    series.push(nums);
                }
            }
            c += 1;
        }
        let k = len(names);
        let cols = map();
        let a = 0;
        while a < k {
            let row = list();
            let b = 0;
            while b < k {
                if a == b {
                    row.push(1.0);
                } else {
                    let xa = new NDArray(list(len(series[a])), core.copy_list(series[a]), "float");
                    let xb = new NDArray(list(len(series[b])), core.copy_list(series[b]), "float");
                    row.push(st.corrcoef(xa, xb));
                }
                b += 1;
            }
            cols.set(names[a], row);
            a += 1;
        }
        let index = list();
        let z = 0;
        while z < k {
            index.push(z);
            z += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// GitHub-flavoured Markdown table of the whole frame.
    public fn to_markdown(self, precision: int = 4) -> string {
        let lines = list();
        let head = list();
        let c = 0;
        while c < len(self.col_names) {
            head.push(self.col_names[c]);
            c += 1;
        }
        lines.push("| " + head.join(" | ") + " |");
        let sep = list();
        c = 0;
        while c < len(head) {
            sep.push("---");
            c += 1;
        }
        lines.push("| " + sep.join(" | ") + " |");
        let i = 0;
        while i < self.row_count() {
            let cells = list();
            let c2 = 0;
            while c2 < len(self.col_names) {
                cells.push(df_val(self.cols[self.col_names[c2]][i], precision, ""));
                c2 += 1;
            }
            lines.push("| " + cells.join(" | ") + " |");
            i += 1;
        }
        return lines.join("\n");
    }

    /// Row positions in the given order (helper for subsetting).
    fn take_rows(self, positions: list) {
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let r = 0;
        while r < len(positions) {
            let src = positions[r];
            let c2 = 0;
            while c2 < len(names) {
                cols[names[c2]].push(self.cols[names[c2]][src]);
                c2 += 1;
            }
            index.push(self.index[src]);
            r += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Aligned text rendering (capped at PRINT_MAX_DF_ROWS).
    public fn str(self, precision: int = 4) -> string {
        let m = self.row_count();
        let head = 0;
        let tail = 0;
        if m > PRINT_MAX_DF_ROWS {
            head = PRINT_MAX_DF_ROWS / 2;
            tail = PRINT_MAX_DF_ROWS - head;
        }
        let rows_out = list();
        let i = 0;
        while i < m {
            if m > PRINT_MAX_DF_ROWS {
                if i == head {
                    rows_out.push(list("...", "..."));
                    i = m - tail;
                    continue;
                }
            }
            let row = list();
            let c = 0;
            while c < len(self.col_names) {
                row.push(df_val(self.cols[self.col_names[c]][i], precision, "NA"));
                c += 1;
            }
            rows_out.push(row);
            i += 1;
        }
        let body = fmt.table_str(self.col_names, rows_out);
        return body + "\n\n[" + string(m) + " rows x " + string(self.col_count()) + " columns]";
    }

    /// Write CSV (headers + rows; null -> empty cell).
    public fn to_csv(self, path: string) {
        let res = write_csv(path, core.copy_list(self.col_names), self.row_values());
        if res.is_err() {
            return res;
        }
        return ok(true);
    }

    /// Write JSON ({"columns": [...], "rows": [[...], ...]}).
    public fn to_json(self, path: string) {
        let payload = map(
            "columns", core.copy_list(self.col_names),
            "rows", self.row_values()
        );
        return write_text_file(path, json_stringify(payload));
    }
}

fn append_joined(left, right, li: int, ri: int, right_names: list, out_cols: map) {
    let c = 0;
    while c < len(left.col_names) {
        let name = left.col_names[c];
        out_cols[name].push(left.cols[name][li]);
        c += 1;
    }
    let r = 0;
    while r < len(right_names) {
        let name = right_names[r];
        out_cols[name].push(right.cols[name][ri]);
        r += 1;
    }
}

/// Format one table cell with a custom float precision.
fn df_val(v, precision: int, na: string) -> string {
    if v == null {
        return na;
    }
    if type_of(v) == "float" {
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
    if type_of(v) == "int" {
        return string(v);
    }
    return string(v);
}

fn is_nan_checked(v) -> bool {
    if v == null {
        return false;
    }
    if type_of(v) == "float" {
        return is_nan(v);
    }
    return false;
}

fn write_text_file(path: string, text: string) {
    let res = write_file(path, text);
    if res.is_err() {
        return err("cannot write " + path + ": " + string(res.unwrap_err()));
    }
    return ok(true);
}

// ---------------------------------------------------------------------------
// JSON serialization (no stringify builtin in the stdlib)
// ---------------------------------------------------------------------------

/// Serialize any value (null/bool/int/float/string/list/map) to JSON text.
public fn json_stringify(v) -> string {
    return json_of(v);
}

fn json_of(v) -> string {
    if v == null {
        return "null";
    }
    let t = type_of(v);
    if t == "bool" {
        if v {
            return "true";
        }
        return "false";
    }
    if t == "int" {
        return string(v);
    }
    if t == "float" {
        if is_nan(v) {
            return "null";
        }
        if v == inf() {
            return "null";
        }
        if v == -inf() {
            return "null";
        }
        return string(v);
    }
    if t == "string" {
        return json_quote(string(v));
    }
    if t == "list" {
        let parts = list();
        let i = 0;
        while i < len(v) {
            parts.push(json_of(v[i]));
            i += 1;
        }
        return "[" + parts.join(",") + "]";
    }
    if t == "map" {
        let ks = v.keys();
        let parts = list();
        let i = 0;
        while i < len(ks) {
            parts.push(json_quote(string(ks[i])) + ":" + json_of(v[ks[i]]));
            i += 1;
        }
        return "{" + parts.join(",") + "}";
    }
    // instances & anything else degrade to their string form
    return json_quote(string(v));
}

fn json_quote(s: string) -> string {
    let out = "\"";
    let i = 0;
    let n = len(s);
    while i < n {
        let ch = s.slice(i, i + 1);
        if ch == "\"" {
            out = out + "\\\"";
        } elif ch == "\\" {
            out = out + "\\\\";
        } elif ch == "\n" {
            out = out + "\\n";
        } elif ch == "\t" {
            out = out + "\\t";
        } elif ch == "\r" {
            out = out + "\\r";
        } else {
            out = out + ch;
        }
        i += 1;
    }
    return out + "\"";
}

/// Parse JSON text and build a DataFrame from {"columns", "rows"}.
public fn read_json_df(path: string) {
    let res = read_file(path);
    if res.is_err() {
        return err("cannot read " + path + ": " + string(res.unwrap_err()));
    }
    let text = string(res.unwrap());
    let data = json_parse(text);
    if not data.has("columns") {
        throw "read_json_df: JSON must contain a 'columns' array";
    }
    if not data.has("rows") {
        throw "read_json_df: JSON must contain a 'rows' array";
    }
    return ok(dataframe(list(data["columns"], data["rows"])));
}
