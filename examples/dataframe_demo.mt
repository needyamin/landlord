// dataframe_demo.mt — Pandas-style data work: filter, sort, group/aggregate,
// join, CSV round-trip.
//
// Run from the package root:  spid3r run examples/dataframe_demo.mt

import "src/lib" as ll;

fn main() {
    let team = ll.dataframe(map(
        "name", list("ada", "linus", "grace", "ken", "margaret", "guido"),
        "dept", list("eng", "eng", "research", "eng", "research", "eng"),
        "years", list(8, 3, 12, 20, 9, 6),
        "salary", list(120.0, 95.0, 140.0, 175.0, 150.0, 130.0)
    ));
    println("== the frame ==");
    println(team.str());

    println("");
    println("== column statistics (describe) ==");
    println(team.describe().str());

    println("");
    println("== filter: eng dept with salary >= 120 ==");
    let rich_eng = team.filter_rows(fn(r) {
        return r["dept"] == "eng" and r["salary"] >= 120.0;
    });
    println(rich_eng.str());

    println("");
    println("== sort by salary descending ==");
    println(team.sort_values("salary", true).head(3).str());

    println("");
    println("== group by dept: headcount + payroll ==");
    let grouped = team.groupby("dept", map(
        "n", fn(rows) { return len(rows); },
        "payroll", fn(rows) {
            let s = 0.0;
            let i = 0;
            while i < len(rows) {
                s += float(rows[i]["salary"]);
                i += 1;
            }
            return s;
        }
    ));
    println(grouped.str());

    println("");
    println("== computed column ==");
    team.assign("bonus_pct", fn(r) {
        if float(r["years"]) >= 10 {
            return 0.15;
        }
        return 0.08;
    });
    println(team.head(4).str());

    println("");
    println("== join with a location table ==");
    let offices = ll.dataframe(map(
        "dept", list("eng", "research", "sales"),
        "city", list("berlin", "zurich", "london")
    ));
    println(team.join(offices, "dept", "left").str());

    println("");
    println("== value counts ==");
    println(team.value_counts("dept").str());

    println("");
    println("== CSV round-trip ==");
    let w = team.to_csv("demo_team.csv");
    println("write ok: " + string(w.is_ok()));
    let back = ll.read_csv_df("demo_team.csv");
    let b = back.unwrap();
    println("read back: " + string(b.row_count()) + " rows; age-like column dtype = " + b.col("years").dtype);
    println(b.head(2).str());

    println("");
    println("== missing data ==");
    let messy = ll.dataframe(map(
        "k", list(1, 2, 3, 4),
        "v", list(10.0, null, 30.0, null)
    ));
    println("is_na:  " + string(messy.is_na().col("v").to_list()));
    println("filled: " + string(messy.fill_na(-1.0, null).col("v").to_list()));
    println("dropped rows: " + string(messy.drop_na(null).row_count()));
}
