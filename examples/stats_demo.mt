// stats_demo.mt — statistical analysis: moments, percentiles, correlations,
// histograms and seeded sampling.
//
// Run from the package root:  spid3r run examples/stats_demo.mt

import "src/lib" as ll;
import "src/rand" as rnd;

fn main() {
    // deterministic sampling: same seed, same stream
    rnd.set_seed(2026);
    let heights = rnd.normal_dist_array(list(1000), 170.0, 10.0);
    println("== sampled population (N(170, 10^2), n=1000) ==");
    println("mean = " + string(ll.mean(heights, null)));
    println("std  = " + string(ll.std(heights, 1)));
    println("min  = " + string(ll.min(heights, null)));
    println("max  = " + string(ll.max(heights, null)));

    println("");
    println("== percentiles ==");
    println("q05 = " + string(ll.percentile(heights, 5.0)));
    println("q50 = " + string(ll.percentile(heights, 50.0)));
    println("q95 = " + string(ll.percentile(heights, 95.0)));

    println("");
    println("== histogram (10 bins) ==");
    let h = ll.hist(heights, 10);
    let counts = h.unwrap()["counts"];
    let edges = h.unwrap()["edges"];
    let i = 0;
    while i < counts.size() {
        println(ll.pad_l(ll.fmt_float(edges.data[i], 1), 6) + " .. " + ll.pad_l(ll.fmt_float(edges.data[i + 1], 1), 6) + "  " + ll.rep("#", counts.data[i]));
        i += 1;
    }

    println("");
    println("== correlation ==");
    // study hours vs grades, with a mildly noisy linear relationship
    let hours = ll.arange(1.0, 11.0, 1.0);
    let grades = ll.add(ll.multiply(hours, 5.0), ll.array(list(2.0, -1.0, 3.0, 0.5, -2.0, 1.5, -0.5, 2.5, 1.0, -1.5), null));
    println("pearson(hours, grades) = " + string(ll.corrcoef(hours, grades)));
    println("spearman(hours, grades) = " + string(ll.spearman(hours, grades)));
    println("cov = " + string(ll.cov(hours, grades)));

    println("");
    println("== skewness & kurtosis of the sample ==");
    println("skewness = " + string(ll.skewness(heights)));
    println("kurtosis (excess) = " + string(ll.kurtosis(heights)));

    println("");
    println("== moving statistics ==");
    let signal = ll.array(list(3.0, 5.0, 4.0, 6.0, 5.0, 7.0, 6.0, 8.0), null);
    println("signal:     " + signal.str());
    println("sma(3):     " + ll.moving_average(signal, 3).str());
    println("ema(0.5):   " + ll.ema(signal, 0.5).str());

    println("");
    println("== value counting ==");
    let rolls = rnd.randint_array(list(2000), 1, 6);
    println("bincount of 2000 dice rolls: " + ll.bincount(rolls, 0).str());
    println("mode of dice: " + string(ll.mode(rolls).unwrap()));
}
