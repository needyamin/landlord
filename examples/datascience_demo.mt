// datascience_demo.mt — one analyst's afternoon, end to end.
//
// messy data -> cleaning -> description -> time series -> grouping ->
// split -> scale -> regression with inference -> metrics -> PCA -> clustering
//
// Run from the package root:  spid3r run examples/datascience_demo.mt

import "src/lib" as ll;

fn main() {
    // -----------------------------------------------------------------------
    // 1. A small, deliberately imperfect dataset
    // -----------------------------------------------------------------------
    // revenue is driven by visits and marketing spend:
    //   revenue ~= 2 * visits + 15 * spend + noise
    let df = ll.dataframe(map(
        "month",   list(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        "region",  list("eu", "eu", "eu", "eu", "us", "us", "us", "us", "apac", "apac", "apac", "apac"),
        "channel", list("web", "store", "web", "store", "web", "store", "web", "store", "web", "store", "web", "store"),
        "visits",  list(120, 140, 150, 160, 200, 210, 230, 240, 90, 95, 110, 120),
        "spend",   list(10.0, 12.0, 11.0, 13.0, 20.0, 21.0, 22.0, 24.0, 6.0, 7.0, 8.0, 9.0),
        "revenue", list(395.0, 456.0, 473.0, 513.0, 706.0, 728.0, 793.0, 835.0, 274.0, 292.0, 347.0, 369.0)
    ));
    println("== raw frame ==");
    println(df.info());
    println("");
    println(df.head(4).str());

    // -----------------------------------------------------------------------
    // 2. Describe (self-labelled) and missing-data handling
    // -----------------------------------------------------------------------
    println("");
    println("== describe ==");
    println(df.describe().str());

    // a hole appears in the data: treat it like a real one
    let holed = df.copy().set_col("revenue", list(
        395.0, 456.0, nan(), 513.0, 706.0, 728.0, 793.0, 835.0, 274.0, 292.0, 347.0, 369.0
    ));
    let rev = ll.array(holed.col("revenue").values, null);
    println("");
    println("== missing data ==");
    println("valid observations : " + string(ll.count_valid(rev, null)) + " / 12");
    println("naive mean         : " + string(ll.mean(rev, null)));
    println("nanmean            : " + string(ll.nanmean(rev, null)));
    println("nanmedian          : " + string(ll.nanmedian(rev, null)));

    // -----------------------------------------------------------------------
    // 3. Time series: momentum and period-over-period change
    // -----------------------------------------------------------------------
    println("");
    println("== month-over-month revenue change (%) ==");
    let pct = df.pct_change("revenue", 1);
    let i = 0;
    while i < df.row_count() {
        let v = pct.get(i);
        if v != null {
            println("  month " + ll.pad_l(string(i + 1), 2) + "  " + ll.pad_l(ll.fmt_float(v * 100.0, 1), 7) + " %");
        }
        i += 1;
    }

    // -----------------------------------------------------------------------
    // 4. Grouping by two keys at once
    // -----------------------------------------------------------------------
    println("");
    println("== revenue by region x channel ==");
    let grouped = df.groupby_multi(list("region", "channel"), map(
        "months", fn(rows) { return len(rows); },
        "revenue", fn(rows) {
            let acc = 0.0;
            let k = 0;
            while k < len(rows) {
                acc += float(rows[k]["revenue"]);
                k += 1;
            }
            return acc;
        }
    ));
    println(grouped.str());

    // -----------------------------------------------------------------------
    // 5. Is the EU/US gap real? A Welch t-test.
    // -----------------------------------------------------------------------
    let eu = ll.array(list(395.0, 456.0, 473.0, 513.0), null);
    let us = ll.array(list(706.0, 728.0, 793.0, 835.0), null);
    let test = ll.t_test_ind(eu, us).unwrap();
    println("");
    println("== Welch t-test: EU vs US revenue ==");
    println("eu mean  = " + string(test["mean1"]));
    println("us mean  = " + string(test["mean2"]));
    println("t = " + string(test["t"]) + "  df = " + string(test["df"]));
    println("p = " + string(test["p"]) + "  -> " + verdict(test["p"]));

    let ci = ll.mean_ci(eu, 0.95).unwrap();
    println("eu mean 95% CI = [" + ll.fmt_float(ci["lo"], 1) + ", " + ll.fmt_float(ci["hi"], 1) + "]");

    // -----------------------------------------------------------------------
    // 6. Regression with inference
    // -----------------------------------------------------------------------
    let X = ll.array(list(
        list(120.0, 10.0), list(140.0, 12.0), list(150.0, 11.0), list(160.0, 13.0),
        list(200.0, 20.0), list(210.0, 21.0), list(230.0, 22.0), list(240.0, 24.0),
        list(90.0, 6.0), list(95.0, 7.0), list(110.0, 8.0), list(120.0, 9.0)
    ), null);
    let y = ll.array(list(395.0, 456.0, 473.0, 513.0, 706.0, 728.0, 793.0, 835.0, 274.0, 292.0, 347.0, 369.0), null);

    let model = ll.ols(X, y, true).unwrap();
    println("");
    println("== OLS: revenue ~ visits + spend ==");
    println("intercept = " + ll.fmt_float(model["intercept"], 3));
    println("coef      = " + ll.fmt_float(ll.get1(model["coef"], 0), 3) + " per visit, "
        + ll.fmt_float(ll.get1(model["coef"], 1), 3) + " per unit of spend");
    println("std err   = " + ll.fmt_float(ll.get1(model["se"], 1), 3) + ", " + ll.fmt_float(ll.get1(model["se"], 2), 3));
    println("p-values  = " + ll.fmt_float(ll.get1(model["p"], 1), 6) + ", " + ll.fmt_float(ll.get1(model["p"], 2), 6));
    println("R^2       = " + ll.fmt_float(model["r2"], 5) + "   adj R^2 = " + ll.fmt_float(model["adj_r2"], 5));
    println("resid sd  = " + ll.fmt_float(model["sigma"], 3));

    // -----------------------------------------------------------------------
    // 7. Train/test split, scaling and out-of-sample metrics
    // -----------------------------------------------------------------------
    let split = ll.train_test_split(X, y, 0.25, 42, true).unwrap();
    println("");
    println("== hold-out evaluation (75/25, seed 42) ==");
    println("train rows = " + string(split["X_train"].shape[0]) + ", test rows = " + string(split["X_test"].shape[0]));

    let scaler = ll.standardize(split["X_train"]).unwrap();
    let Xtr = scaler["X"];
    let Xte = ll.apply_scaler(split["X_test"], scaler["mean"], scaler["std"]);
    let trained = ll.ols(Xtr, split["y_train"], true).unwrap();
    let pred = ll.add(
        ll.matmul(Xte, trained["coef"]),
        trained["intercept"]
    );
    println("rmse = " + ll.fmt_float(ll.rmse(split["y_test"], pred), 3));
    println("mae  = " + ll.fmt_float(ll.mae(split["y_test"], pred), 3));
    println("r2   = " + ll.fmt_float(ll.r2_score(split["y_test"], pred), 4));

    // -----------------------------------------------------------------------
    // 8. Dimensionality: how much of the variance is one factor?
    // -----------------------------------------------------------------------
    let pc = ll.pca(X, 2).unwrap();
    println("");
    println("== PCA on (visits, spend) ==");
    println("explained variance = " + pc["explained_variance"].str());
    println("explained ratio    = " + pc["explained_ratio"].str());

    // -----------------------------------------------------------------------
    // 9. Clustering the stores
    // -----------------------------------------------------------------------
    let km = ll.kmeans(X, 3, 100, 7, 1.0e-10).unwrap();
    println("");
    println("== k-means (k = 3) on visits x spend ==");
    println("centroids:");
    println(km["centroids"].str());
    println("labels    = " + km["labels"].str());
    println("inertia   = " + ll.fmt_float(km["inertia"], 3));

    // -----------------------------------------------------------------------
    // 10. A classification sanity check
    // -----------------------------------------------------------------------
    let truth = ll.array(list(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2), null);
    let guess = ll.array(list(0, 0, 1, 0, 1, 1, 1, 1, 2, 2, 1, 2), null);
    let rep = ll.classification_report(truth, guess, 3).unwrap();
    println("");
    println("== classification report (3 classes) ==");
    println("accuracy    = " + ll.fmt_float(rep["accuracy"], 4));
    println("precision   = " + rep["precision"].str());
    println("recall      = " + rep["recall"].str());
    println("f1          = " + rep["f1"].str());
    println("macro f1    = " + ll.fmt_float(rep["macro_f1"], 4));
    println("confusion:");
    println(rep["confusion"].str());
}

fn verdict(p: float) -> string {
    if p < 0.01 {
        return "significant at 1%";
    }
    if p < 0.05 {
        return "significant at 5%";
    }
    if p < 0.10 {
        return "marginal at 10%";
    }
    return "not significant";
}
