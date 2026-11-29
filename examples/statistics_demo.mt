// statistics_demo.mt — a complete statistical workup, the way an analyst
// would actually run it.
//
//   describe -> check assumptions -> compare groups -> quantify effects ->
//   correct for multiplicity -> check dependence -> model and diagnose
//
// Run from the package root:  spid3r run examples/statistics_demo.mt

import "src/lib" as ll;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Three teaching methods, six students each
    // -----------------------------------------------------------------------
    let method_a = ll.array(list(72.0, 68.0, 75.0, 70.0, 74.0, 71.0), null);
    let method_b = ll.array(list(78.0, 82.0, 80.0, 76.0, 79.0, 81.0), null);
    let method_c = ll.array(list(85.0, 88.0, 84.0, 90.0, 87.0, 86.0), null);
    let all = ll.vstack(list(method_a, method_b, method_c));
    let flat = ll.ravel(all);

    // -----------------------------------------------------------------------
    // 2. Describe: location, spread, shape
    // -----------------------------------------------------------------------
    println("== descriptive statistics (n = 18) ==");
    println("mean            " + f3(ll.mean(flat, null)));
    println("median          " + f3(ll.median(flat)));
    println("trimmed (10%)   " + f3(ll.trimmed_mean(flat, 0.1)));
    println("std (ddof=1)    " + f3(ll.std(flat, 1)));
    println("IQR             " + f3(ll.iqr(flat)));
    println("MAD (scaled)    " + f3(ll.mad_normal(flat)));
    println("CV              " + f3(ll.cv(flat)));
    println("skewness        " + f3(ll.skewness_corrected(flat)));
    println("excess kurtosis " + f3(ll.kurtosis_corrected(flat)));
    let five = ll.five_number(flat);
    println("five-number     min " + f1(five["min"]) + "  q1 " + f1(five["q1"])
        + "  med " + f1(five["median"]) + "  q3 " + f1(five["q3"]) + "  max " + f1(five["max"]));

    // -----------------------------------------------------------------------
    // 3. Are the normality assumptions plausible?
    // -----------------------------------------------------------------------
    println("");
    println("== normality checks on the pooled scores ==");
    let jb = ll.jarque_bera(flat).unwrap();
    println("Jarque-Bera  JB=" + f3(jb["jb"]) + "  p=" + f4(jb["p"]));
    let ad = ll.anderson_darling(flat).unwrap();
    println("Anderson-Darling  A2=" + f3(ad["a2"]) + "  p=" + f4(ad["p"]));
    let ks = ll.ks_test_1samp(flat, fn(v) {
        return ll.norm_cdf((v - ll.mean(flat, null)) / ll.std(flat, 1));
    }).unwrap();
    println("KS (fitted)  D=" + f4(ks["d"]) + "  p=" + f4(ks["p"]) + "  [" + ks["method"] + "]");

    // equal variances across methods?
    let lev = ll.levene_test(list(method_a, method_b, method_c), "median").unwrap();
    println("Levene (Brown-Forsythe)  F=" + f3(lev["f"]) + "  p=" + f4(lev["p"]));
    let bar = ll.bartlett_test(list(method_a, method_b, method_c)).unwrap();
    println("Bartlett  chi2=" + f3(bar["chi2"]) + "  p=" + f4(bar["p"]));

    // -----------------------------------------------------------------------
    // 4. One-sample inference on method A
    // -----------------------------------------------------------------------
    println("");
    println("== method A vs the school benchmark of 70 ==");
    let t1 = ll.t_test_1samp(method_a, 70.0).unwrap();
    println("t=" + f3(t1["t"]) + "  df=" + string(t1["df"]) + "  p=" + f4(t1["p"]));
    let ci = ll.mean_ci(method_a, 0.95).unwrap();
    println("mean " + f2(ci["mean"]) + "  95% CI [" + f2(ci["lo"]) + ", " + f2(ci["hi"]) + "]");
    let wx = ll.wilcoxon_signed_rank(method_a, null, 70.0).unwrap();
    println("Wilcoxon signed-rank  W=" + f1(wx["w"]) + "  p=" + f4(wx["p"]) + "  [" + wx["method"] + "]");
    let sg = ll.sign_test(method_a, null, 70.0).unwrap();
    println("sign test  positives=" + string(sg["positives"]) + "  p=" + f4(sg["p"]));

    // -----------------------------------------------------------------------
    // 5. Two-group comparison: A vs C
    // -----------------------------------------------------------------------
    println("");
    println("== method A vs method C ==");
    let welch = ll.t_test_ind(method_a, method_c).unwrap();
    println("Welch t=" + f3(welch["t"]) + "  df=" + f2(welch["df"]) + "  p=" + f6(welch["p"]));
    let pooled = ll.t_test_ind_pooled(method_a, method_c).unwrap();
    println("pooled t=" + f3(pooled["t"]) + "  df=" + string(pooled["df"]) + "  p=" + f6(pooled["p"]));
    let mw = ll.mann_whitney_u(method_a, method_c).unwrap();
    println("Mann-Whitney U=" + f1(mw["u"]) + "  p=" + f6(mw["p"]) + "  [" + mw["method"] + "]");
    let kst = ll.ks_test_2samp(method_a, method_c).unwrap();
    println("KS  D=" + f3(kst["d"]) + "  p=" + f6(kst["p"]) + "  [" + kst["method"] + "]");
    println("Cohen's d=" + f3(ll.cohens_d(method_a, method_c))
        + "  Hedges' g=" + f3(ll.hedges_g(method_a, method_c))
        + "  Cliff's delta=" + f3(ll.cliffs_delta(method_a, method_c)));

    // -----------------------------------------------------------------------
    // 6. All three groups: ANOVA, post-hoc, and the rank alternative
    // -----------------------------------------------------------------------
    println("");
    println("== one-way ANOVA across the three methods ==");
    let av = ll.anova_oneway(list(method_a, method_b, method_c)).unwrap();
    println("F(" + string(av["df1"]) + "," + string(av["df2"]) + ")=" + f2(av["f"])
        + "  p=" + f6(av["p"]));
    println("eta^2=" + f3(av["eta_sq"]) + "  omega^2=" + f3(av["omega_sq"]));
    let pw = ll.pairwise_t_test(list(method_a, method_b, method_c), "holm").unwrap();
    println("post-hoc (Holm-adjusted p):");
    println("  A vs B  t=" + f2(ll.get2(pw["t"], 1, 0)) + "  p=" + f4(ll.get2(pw["p_adjusted"], 1, 0)));
    println("  A vs C  t=" + f2(ll.get2(pw["t"], 2, 0)) + "  p=" + f6(ll.get2(pw["p_adjusted"], 2, 0)));
    println("  B vs C  t=" + f2(ll.get2(pw["t"], 2, 1)) + "  p=" + f4(ll.get2(pw["p_adjusted"], 2, 1)));
    let kw = ll.kruskal_wallis(list(method_a, method_b, method_c)).unwrap();
    println("Kruskal-Wallis H=" + f3(kw["h"]) + "  df=" + string(kw["df"]) + "  p=" + f4(kw["p"]));

    // -----------------------------------------------------------------------
    // 7. A two-way layout: method x term
    // -----------------------------------------------------------------------
    println("");
    println("== two-way layout (method x term, one obs per cell) ==");
    let tw = ll.anova_twoway(ll.array(list(
        list(70.0, 74.0),
        list(79.0, 81.0),
        list(86.0, 88.0)
    ), null)).unwrap();
    println("method  F=" + f2(tw["f_a"]) + "  p=" + f4(tw["p_a"]));
    println("term    F=" + f2(tw["f_b"]) + "  p=" + f4(tw["p_b"]));
    println("SS total = SS_method + SS_term + SS_resid  ->  "
        + f1(tw["ss_a"] + tw["ss_b"] + tw["ss_e"]) + " = " + f1(tw["ss_total"]));

    // -----------------------------------------------------------------------
    // 8. Categorical data
    // -----------------------------------------------------------------------
    println("");
    println("== pass/fail by method ==");
    let table = ll.array(list(list(5.0, 1.0), list(2.0, 4.0), list(1.0, 5.0)), null);
    let chi = ll.chi2_contingency(table).unwrap();
    println("chi2=" + f3(chi["chi2"]) + "  df=" + string(chi["df"]) + "  p=" + f4(chi["p"]));
    println("Cramer's V=" + f3(ll.cramers_v(chi["chi2"], chi["n"], 3, 2)));
    let fe = ll.fisher_exact(5, 1, 1, 5).unwrap();
    println("Fisher (A vs C 2x2)  p=" + f4(fe["p"]) + "  odds ratio=" + f2(fe["odds_ratio"]));
    let gof = ll.chi2_gof(ll.array(list(10.0, 14.0, 6.0), null), null).unwrap();
    println("goodness-of-fit vs uniform  chi2=" + f2(gof["chi2"]) + "  p=" + f4(gof["p"]));

    // -----------------------------------------------------------------------
    // 9. Association
    // -----------------------------------------------------------------------
    let hours = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0), null);
    let score = ll.array(list(52.0, 58.0, 61.0, 66.0, 65.0, 72.0, 78.0, 79.0, 85.0, 88.0), null);
    let prior = ll.array(list(60.0, 62.0, 61.0, 65.0, 64.0, 68.0, 70.0, 71.0, 74.0, 75.0), null);
    println("");
    println("== association between study hours and score ==");
    let pe = ll.pearson_test(hours, score).unwrap();
    println("Pearson r=" + f3(pe["r"]) + "  t=" + f2(pe["t"]) + "  p=" + f6(pe["p"]));
    let sp = ll.spearman_test(hours, score).unwrap();
    println("Spearman rho=" + f3(sp["rho"]) + "  p=" + f6(sp["p"]));
    let kd = ll.kendall_tau(hours, score).unwrap();
    println("Kendall tau=" + f3(kd["tau"]) + "  p=" + f6(kd["p"]) + "  [" + kd["method"] + "]");
    let partial = ll.partial_corr(hours, score, list(prior)).unwrap();
    println("partial r | prior score = " + f3(partial["r"]) + "  p=" + f4(partial["p"]));

    // -----------------------------------------------------------------------
    // 10. Multiplicity, resampling, planning
    // -----------------------------------------------------------------------
    println("");
    println("== five exploratory tests, corrected ==");
    let ps = ll.array(list(0.001, 0.013, 0.021, 0.048, 0.049), null);
    let holm = ll.p_adjust(ps, "holm", 0.05).unwrap();
    let bh = ll.p_adjust(ps, "fdr_bh", 0.05).unwrap();
    println("raw        " + ps.str());
    println("Holm       " + holm["p_adjusted"].str());
    println("Benjamini  " + bh["p_adjusted"].str());

    let boot = ll.bootstrap_ci(method_a, fn(v) {
        let acc = 0.0;
        let i = 0;
        while i < len(v) {
            acc += v[i];
            i += 1;
        }
        return acc / float(len(v));
    }, 2000, 0.95, 11).unwrap();
    println("bootstrap mean CI  [" + f2(boot["lo"]) + ", " + f2(boot["hi"]) + "]  (2000 resamples)");
    let perm = ll.permutation_test(method_a, method_c, 2000, 5).unwrap();
    println("permutation test  observed diff=" + f2(perm["observed_diff"]) + "  p=" + f6(perm["p"]));
    println("power for d=0.8, n=20/group  " + f3(ll.power_z_test(0.8, 20, 0.05))
        + "   n needed for 80% power at d=0.5: " + string(ll.sample_size_z(0.5, 0.8, 0.05)));

    // -----------------------------------------------------------------------
    // 11. Dependence over time
    // -----------------------------------------------------------------------
    let series = ll.array(list(
        10.0, 12.0, 11.0, 14.0, 13.0, 16.0, 15.0, 18.0, 17.0, 20.0,
        19.0, 22.0, 21.0, 24.0, 23.0, 26.0
    ), null);
    println("");
    println("== a trending series ==");
    let ac = ll.acf(series, 4).unwrap();
    println("ACF  " + ac["acf"].str());
    let lb = ll.ljung_box(series, 6, 0).unwrap();
    println("Ljung-Box Q=" + f2(lb["q"]) + "  df=" + string(lb["df"]) + "  p=" + f6(lb["p"]));
    let d1 = ll.diff_n(series, 1, 1).unwrap();
    let lb2 = ll.ljung_box(d1, 6, 0).unwrap();
    println("after differencing  p=" + f4(lb2["p"]) + "  (level trend gone, lag-1 oscillation remains)");

    // -----------------------------------------------------------------------
    // 12. Regression with diagnostics
    // -----------------------------------------------------------------------
    println("");
    println("== score ~ hours + prior ==");
    let X = ll.hstack(list(ll.expand_dims(hours, 1), ll.expand_dims(prior, 1)));
    let model = ll.ols(X, score, true).unwrap();
    println("intercept " + f2(model["intercept"]) + "  coef " + model["coef"].str());
    println("se        " + model["se"].str());
    println("p         " + model["p"].str());
    println("R^2=" + f4(model["r2"]) + "  adj R^2=" + f4(model["adj_r2"]) + "  sigma=" + f3(model["sigma"]));
    let cci = ll.coef_ci(model, 0.95).unwrap();
    println("95% CI    [" + f2(ll.get1(cci["lo"], 1)) + ", " + f2(ll.get1(cci["hi"], 1)) + "] for hours");
    println("VIF       " + ll.vif(X).str());
    println("Durbin-Watson " + f3(ll.durbin_watson(model["resid"])));
    let inf = ll.influence(X, score, true).unwrap();
    let max_cook = ll.max(inf["cooks_distance"], null);
    println("max Cook's D " + f3(max_cook) + "  (threshold 4/n = " + f3(4.0 / 10.0) + ")");
    let rs = ll.residual_summary(model["resid"]).unwrap();
    println("residuals  skew=" + f3(rs["skewness"]) + "  JB p=" + f3(rs["jb_p"]));
}

fn f1(v) -> string {
    return ll.fmt_float(float(v), 1);
}

fn f2(v) -> string {
    return ll.fmt_float(float(v), 2);
}

fn f3(v) -> string {
    return ll.fmt_float(float(v), 3);
}

fn f4(v) -> string {
    return ll.fmt_float(float(v), 4);
}

fn f6(v) -> string {
    return ll.fmt_float(float(v), 6);
}
