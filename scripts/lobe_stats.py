"""Lobe statistics of a control and an APAP group: lobe and animal tables, group tests, lobe effects, correlations.

    cd ~/Projects/slideviz
    uv run --no-sync python scripts/lobe_stats.py --results <run>/results.tsv --liver <lobe_liver_shares.py out> \
        --out <dir> [--keep <tsv>] [--prenecrosis <lobe_readout.py readout.tsv>]
"""

from __future__ import annotations

import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

STAINS = ["cyp2e1", "cyp1a2", "cyp3a4", "gs", "hmgb1"]
LOBES = ["LLL", "ML", "RL", "CL"]
GROUPS = ["control", "APAP"]
BOOT = 10000  # bootstrap draws of the difference of medians
MIN_CI = 4  # animals per group from which the bootstrap interval is reported
SLIDE = re.compile(r"((?:apap|ct)-\d+)_(lll|ml|rl|cl)(?:_(\w+))?$")


def parse_slide(stem: str) -> tuple[str, str, str | None]:
    """Animal, lobe and stain from a run slide stem or lobe key."""
    match = SLIDE.search(stem)
    return match.group(1), match.group(2).upper(), match.group(3)


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p values, NaN kept."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def compare(control: np.ndarray, apap: np.ndarray, rng: np.random.Generator) -> dict:
    """Mann-Whitney U, difference of medians (APAP minus control), bootstrap 95 % interval from MIN_CI per group."""
    control, apap = control[~np.isnan(control)], apap[~np.isnan(apap)]
    row = {"n_control": len(control), "n_apap": len(apap),
           "median_control": np.median(control) if len(control) else np.nan,
           "median_apap": np.median(apap) if len(apap) else np.nan}
    if len(control) < 2 or len(apap) < 2:
        return row | {"diff_medians": np.nan, "ci_low": np.nan, "ci_high": np.nan, "U": np.nan,
                      "prob_apap_higher": np.nan, "p": np.nan}
    test = stats.mannwhitneyu(apap, control, alternative="two-sided")
    # drawn for every comparison, also those below MIN_CI
    boot = (np.median(rng.choice(apap, (BOOT, len(apap))), axis=1)
            - np.median(rng.choice(control, (BOOT, len(control))), axis=1))
    small = min(len(control), len(apap)) < MIN_CI
    return row | {"diff_medians": row["median_apap"] - row["median_control"],
                  "ci_low": np.nan if small else np.percentile(boot, 2.5),
                  "ci_high": np.nan if small else np.percentile(boot, 97.5), "U": float(test.statistic),
                  "prob_apap_higher": float(test.statistic) / (len(apap) * len(control)), "p": float(test.pvalue)}


def run_stems(liver: Path) -> set[str]:
    """Slide stems of the run: every readout grid and its reference slide."""
    grid = pd.read_csv(liver / "positive_grid.tsv", sep="\t")
    return set(grid["slide"]) | set(grid["reference"])


def load_keep(path: Path | None, stems: set[str]) -> tuple[set[str], list[str]]:
    """Run slide stems called drop (decision where filled, else proposal) and log lines on the keep file."""
    if path is None:
        return set(), ["keep filter: none, all rows"]
    keep = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "slide_stem" not in keep.columns or not {"decision", "proposal"} & set(keep.columns):
        raise SystemExit(f"keep file {path}: needs a slide_stem column and a decision or proposal column, "
                         f"has {list(keep.columns)}")
    blank = pd.Series("", index=keep.index)
    proposal = keep.get("proposal", blank).str.strip().str.lower()
    decision = keep.get("decision", blank).str.strip().str.lower()
    call = decision.where(decision != "", proposal)
    stem = keep["slide_stem"].str.strip()
    in_run = stem.isin(stems)
    drops = set(stem[(call == "drop") & in_run])
    unmatched = keep[(call == "drop") & ~in_run]
    other = sorted(set(call[in_run]) - {"keep", "drop", "unsure"})
    lines = [(f"keep filter: {path}; {len(keep)} rows, call from decision on {int((decision != '').sum())}, "
              f"from proposal on {int((decision == '').sum())}"),
             f"dropped: {len(drops)} run slides; drop rows matching no run slide: {len(unmatched)}"]
    lines += [f"  not in the run: {' '.join(str(r.get(c, '')) for c in ('animal', 'lobe', 'stain'))} "
              f"{r['slide_stem'] or '(no slide_stem)'}" for _, r in unmatched.iterrows()]
    lines.append(f"kept: {int(((call == 'keep') & in_run).sum())} keep and {int(((call == 'unsure') & in_run).sum())} "
                 f"unsure rows of run slides; run slides absent from the file: {len(stems - set(stem))}")
    if other:
        lines.append(f"  other calls, kept: {other}")
    return drops, lines


def lobe_tables(args: argparse.Namespace, drops: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Tidy lobe-and-stain table, one row per lobe, and the dropped reference slides whose lobe values were blanked."""
    results = pd.read_csv(args.results, sep="\t")
    results["group"] = np.where(results["dose_mg_per_kg"] == 0, "control", "APAP")
    grid = pd.read_csv(args.liver / "positive_grid.tsv", sep="\t")
    grid[["animal", "lobe", "stain"]] = [parse_slide(s) for s in grid["slide"]]
    liver = pd.read_csv(args.liver / "positive_liver.tsv", sep="\t")
    liver[["animal", "lobe"]] = [parse_slide(s)[:2] for s in liver["lobe"]]
    necrosis = pd.read_csv(args.liver / "necrosis_liver.tsv", sep="\t")
    necrosis[["animal", "lobe"]] = [parse_slide(s)[:2] for s in necrosis["lobe"]]
    rows = []
    for _, r in results.iterrows():
        for stain in STAINS:
            run_pct = r[f"{stain}_positive_pct"]
            if pd.isna(run_pct):
                continue
            rows.append({"animal": r["animal"], "group": r["group"], "lobe": r["lobe"], "stain": stain,
                         "grade": r[f"{stain}_grade"], "positive_pct_run": run_pct,
                         "positive_surviving_pct_run": r[f"{stain}_positive_surviving_pct"]})
    table = pd.DataFrame(rows)
    table = table.merge(grid[["animal", "lobe", "stain", "slide", "reference", "positive_pct_tissue"]].rename(
        columns={"slide": "slide_stem"}), on=["animal", "lobe", "stain"], how="left")
    table["reference_stain"] = table["reference"].str.rsplit("_", n=1).str[1]
    table = table.drop(columns="reference").merge(liver[["animal", "lobe", "stain", "positive_pct_liver"]],
                                                  on=["animal", "lobe", "stain"], how="left")
    lobes = results[["animal", "group", "lobe", "tissue_mm2", "necrotic_pct"]].rename(
        columns={"necrotic_pct": "necrotic_pct_map_tissue"})
    lobes = lobes.merge(necrosis[["animal", "lobe", "non_liver_pct", "map_pct_liver", "label_pct_liver"]].rename(
        columns={"map_pct_liver": "necrotic_pct_map_liver", "label_pct_liver": "necrotic_pct_label_liver"}),
        on=["animal", "lobe"], how="left")
    lobes["prenecrotic_pct"] = np.nan
    if args.prenecrosis:
        pre = pd.read_csv(args.prenecrosis, sep="\t")
        if not {"lobe", "prenecrotic_pct"} <= set(pre.columns):
            raise SystemExit(f"pre-necrosis file {args.prenecrosis}: needs lobe and prenecrotic_pct, "
                             f"has {list(pre.columns)}")
        pre[["animal", "lobe"]] = [parse_slide(s)[:2] for s in pre["lobe"]]
        lobes = lobes.drop(columns="prenecrotic_pct").merge(pre[["animal", "lobe", "prenecrotic_pct"]],
                                                            on=["animal", "lobe"], how="left")
    references = set(grid["reference"])
    blanked = []
    for stem in sorted(drops):
        a, lobe, stain = parse_slide(stem)
        if stain != "he" and stem not in references:
            continue
        blanked.append(stem)
        hit = (lobes["animal"] == a) & (lobes["lobe"] == lobe)
        lobes.loc[hit, ["necrotic_pct_map_tissue", "necrotic_pct_map_liver", "necrotic_pct_label_liver",
                        "prenecrotic_pct", "non_liver_pct"]] = np.nan
        table.loc[(table["animal"] == a) & (table["lobe"] == lobe),
                  ["positive_pct_liver", "positive_surviving_pct_run"]] = np.nan
    table = table[~table["slide_stem"].isin(drops)].copy()
    table["liver_checked"] = np.where(table["positive_pct_liver"].notna(), "yes", "no")
    table["positive_pct"] = table["positive_pct_liver"].fillna(table["positive_pct_tissue"])
    table = table.merge(lobes[["animal", "lobe", "necrotic_pct_map_tissue", "necrotic_pct_map_liver",
                               "necrotic_pct_label_liver", "prenecrotic_pct"]], on=["animal", "lobe"], how="left")
    order = {name: i for i, name in enumerate(LOBES)}
    sort = ["group", "animal", "lobe_order"]
    for frame in (table, lobes):
        frame["lobe_order"] = frame["lobe"].map(order)
    table = table.sort_values(sort + ["stain"], ascending=[False, True, True, True]).drop(columns="lobe_order")
    lobes = lobes.sort_values(sort, ascending=[False, True, True]).drop(columns="lobe_order")
    cols = ["animal", "group", "lobe", "stain", "slide_stem", "reference_stain", "grade", "liver_checked",
            "positive_pct", "positive_pct_liver", "positive_pct_tissue", "positive_pct_run",
            "positive_surviving_pct_run", "necrotic_pct_map_tissue", "necrotic_pct_map_liver",
            "necrotic_pct_label_liver", "prenecrotic_pct"]
    wide = table.pivot(index=["animal", "lobe"], columns="stain", values="positive_pct")
    lobes = lobes.merge(wide.reset_index(), on=["animal", "lobe"], how="left")
    return table[cols], lobes, blanked


def prenecrosis_lines(path: Path | None, lobes: pd.DataFrame) -> list[str]:
    """Log lines comparing the lobe table's pre-necrosis with the readout file it came from."""
    if path is None:
        return ["pre-necrosis: no file given, column empty"]
    pre = pd.read_csv(path, sep="\t")
    pre[["animal", "lobe"]] = [parse_slide(s)[:2] for s in pre["lobe"]]
    both = pre.merge(lobes[["animal", "lobe", "prenecrotic_pct"]], on=["animal", "lobe"], how="outer",
                     suffixes=("_file", "_table"), indicator=True)
    matched = both[both["_merge"] == "both"]
    filled = matched.dropna(subset=["prenecrotic_pct_table"])
    diff = (filled["prenecrotic_pct_file"] - filled["prenecrotic_pct_table"]).abs()
    only_file = [f"{a}_{lobe}" for a, lobe in both.loc[both["_merge"] == "left_only", ["animal", "lobe"]].to_numpy()]
    return [f"pre-necrosis: read {path}, column prenecrotic_pct (percent of liver), {len(pre)} lobes",
            (f"  {len(filled)} lobes of the table carry it, largest difference to the file "
             f"{diff.max() if len(diff) else float('nan'):.6f}; empty in the table (dropped H&E or empty in the "
             f"file): {len(matched) - len(filled)}; file lobes not in the table: {only_file or 'none'}")]


def animal_table(table: pd.DataFrame, lobes: pd.DataFrame) -> pd.DataFrame:
    """One row per animal: lobe means of necrosis and of each stain's main positive share."""
    nec = ["necrotic_pct_map_liver", "necrotic_pct_label_liver", "necrotic_pct_map_tissue", "prenecrotic_pct"]
    base = lobes.groupby("animal").agg(group=("group", "first"),
                                       n_lobes_he=("necrotic_pct_map_liver", "count"),
                                       **{c: (c, "mean") for c in nec})
    base["liver_checked"] = np.where(base["n_lobes_he"] > 0, "yes", "no")
    means = table.pivot_table(index="animal", columns="stain", values="positive_pct", aggfunc="mean")
    counts = table.pivot_table(index="animal", columns="stain", values="positive_pct", aggfunc="count")
    out = base.join(means.add_prefix("positive_")).join(counts.add_prefix("n_lobes_"))
    out = out.reset_index()
    out["num"] = out["animal"].str.split("-").str[1].astype(int)
    out = out.sort_values(["group", "num"], ascending=[False, True]).drop(columns="num")
    return out.round(3)


def group_tests(table: pd.DataFrame, lobes: pd.DataFrame, animals: pd.DataFrame, rng) -> tuple[pd.DataFrame, ...]:
    """Control against APAP per stain on animal means and per lobe, Holm over stains."""
    rows = []
    for measure in ("positive_pct", "positive_pct_tissue"):
        means = table.groupby(["animal", "group", "stain"])[measure].mean().reset_index()
        block = []
        for stain in STAINS:
            sub = means[means["stain"] == stain]
            values = {g: sub.loc[sub["group"] == g, measure].to_numpy(float) for g in GROUPS}
            block.append({"measure": measure, "variable": stain} | compare(values["control"], values["APAP"], rng))
        for r, adj in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = adj
        rows += block
    for variable in ("necrotic_pct_map_liver", "necrotic_pct_label_liver", "necrotic_pct_map_tissue",
                     "prenecrotic_pct"):
        values = {g: animals.loc[animals["group"] == g, variable].to_numpy(float) for g in GROUPS}
        rows.append({"measure": "lobe mean", "variable": variable}
                    | compare(values["control"], values["APAP"], rng) | {"p_holm": np.nan})
    per_lobe = []
    for lobe in LOBES:
        for stain in STAINS:
            sub = table[(table["stain"] == stain) & (table["lobe"] == lobe)]
            values = {g: sub.loc[sub["group"] == g, "positive_pct"].to_numpy(float) for g in GROUPS}
            per_lobe.append({"lobe": lobe, "variable": stain} | compare(values["control"], values["APAP"], rng))
        for variable in ("necrotic_pct_map_liver", "prenecrotic_pct"):
            sub = lobes[lobes["lobe"] == lobe]
            values = {g: sub.loc[sub["group"] == g, variable].to_numpy(float) for g in GROUPS}
            per_lobe.append({"lobe": lobe, "variable": variable} | compare(values["control"], values["APAP"], rng)
                            | {"p_holm": np.nan})
    stain_rows = [r for r in per_lobe if r["variable"] in STAINS]
    for r, adj in zip(stain_rows, holm([r["p"] for r in stain_rows])):
        r["p_holm"] = adj
    return pd.DataFrame(rows).round(4), pd.DataFrame(per_lobe).round(4)


def lobe_effects(table: pd.DataFrame, lobes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman test over the four lobes per variable and group, and median paired lobe differences."""
    long = table[["animal", "group", "lobe", "stain", "positive_pct"]].rename(
        columns={"stain": "variable", "positive_pct": "value"})
    for variable in ("necrotic_pct_map_liver", "prenecrotic_pct"):
        extra = lobes[["animal", "group", "lobe", variable]].rename(columns={variable: "value"})
        long = pd.concat([long, extra.assign(variable=variable)])
    tests, pairs = [], []
    for variable in STAINS + ["necrotic_pct_map_liver", "prenecrotic_pct"]:
        for group in GROUPS:
            sub = long[(long["variable"] == variable) & (long["group"] == group)].dropna(subset=["value"])
            wide = sub.pivot(index="animal", columns="lobe", values="value").reindex(columns=LOBES).dropna()
            n = len(wide)
            row = {"variable": variable, "group": group, "n_animals": n, "chi2": np.nan, "p": np.nan}
            if n >= 3 and wide.to_numpy().std() > 0:
                test = stats.friedmanchisquare(*[wide[lobe] for lobe in LOBES])
                row |= {"chi2": float(test.statistic), "p": float(test.pvalue)}
            row["median_by_lobe"] = " / ".join(f"{lobe} {wide[lobe].median():.2f}" for lobe in LOBES) if n else ""
            tests.append(row)
            for a, b in itertools.combinations(LOBES, 2):
                diff = (wide[a] - wide[b]).to_numpy()
                pairs.append({"variable": variable, "group": group, "pair": f"{a} - {b}", "n_animals": n,
                              "median_diff": np.median(diff) if n else np.nan,
                              "min_diff": diff.min() if n else np.nan, "max_diff": diff.max() if n else np.nan,
                              "animals_a_higher": int((diff > 0).sum())})
    return pd.DataFrame(tests).round(4), pd.DataFrame(pairs).round(3)


def spearman(frame: pd.DataFrame, columns: list[str], level: str) -> list[dict]:
    """Spearman rho, p and n for every pair of columns."""
    rows = []
    for a, b in itertools.combinations(columns, 2):
        pair = frame[[a, b]].dropna()
        row = {"level": level, "var_a": a, "var_b": b, "n": len(pair), "rho": np.nan, "p": np.nan}
        if len(pair) >= 4 and pair[a].nunique() > 1 and pair[b].nunique() > 1:
            test = stats.spearmanr(pair[a], pair[b])
            row |= {"rho": float(test.statistic), "p": float(test.pvalue)}
        rows.append(row)
    return rows


def correlations(lobes: pd.DataFrame, animals: pd.DataFrame) -> pd.DataFrame:
    """Stain against stain and against necrosis across lobes (all, APAP, control) and across animal means."""
    variables = STAINS + ["necrotic_pct_map_liver", "necrotic_pct_label_liver", "prenecrotic_pct"]
    rows = spearman(lobes, variables, "lobes, all")
    rows += spearman(lobes[lobes["group"] == "APAP"], variables, "lobes, APAP")
    rows += spearman(lobes[lobes["group"] == "control"], variables, "lobes, control")
    renamed = animals.rename(columns={f"positive_{s}": s for s in STAINS})
    rows += spearman(renamed, variables, "animal means, all")
    rows += spearman(renamed[renamed["group"] == "APAP"], variables, "animal means, APAP")
    return pd.DataFrame(rows).round(4)


def main() -> None:
    """Write the tables and print the test summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="results.tsv of the run")
    parser.add_argument("--liver", type=Path, required=True, help="output folder of lobe_liver_shares.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for the tables")
    parser.add_argument("--keep", type=Path, help="keep or drop table of the slides")
    parser.add_argument("--prenecrosis", type=Path, help="readout.tsv with lobe and prenecrotic_pct")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    drops, keep_lines = load_keep(args.keep, run_stems(args.liver))
    table, lobes, blanked = lobe_tables(args, drops)
    keep_lines.append(f"dropped reference slides (H&E or the lobe's reference), lobe values blanked: "
                      f"{', '.join(blanked) or 'none'}")
    animals = animal_table(table, lobes)
    tests, per_lobe = group_tests(table, lobes, animals, rng)
    friedman, pairs = lobe_effects(table, lobes)
    corr = correlations(lobes, animals)
    outputs = {"lobe_stain.tsv": table, "lobes.tsv": lobes, "animals.tsv": animals, "group_tests.tsv": tests,
               "group_tests_by_lobe.tsv": per_lobe, "lobe_friedman.tsv": friedman, "lobe_pairs.tsv": pairs,
               "spearman.tsv": corr}
    for name, frame in outputs.items():
        frame.to_csv(args.out / name, sep="\t", index=False)
    print("\n".join(keep_lines))
    print("\n".join(prenecrosis_lines(args.prenecrosis, lobes)))
    print(f"{len(table)} lobe-stain rows, {len(lobes)} lobes, {len(animals)} animals")
    main_tests = tests.loc[tests["measure"] == "positive_pct", "p"].notna().sum()
    print(f"group tests: Holm over {int(main_tests)} stain tests with a p value (of {len(STAINS)})")
    lobe_tests = int(per_lobe.loc[per_lobe["variable"].isin(STAINS), "p"].notna().sum())
    print(f"bootstrap interval left out where a group has fewer than {MIN_CI} animals; "
          f"per-lobe Holm over {lobe_tests} lobe-stain tests run (of {len(LOBES) * len(STAINS)}; a test needs at "
          "least 2 animals per group)")
    print(f"Spearman: {int(corr['p'].notna().sum())} tests with a p value, none corrected")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tests.to_string(index=False))
        print(friedman.to_string(index=False))


if __name__ == "__main__":
    main()
