import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from time import perf_counter

pd.set_option("display.max_columns", 12)
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.figsize": (10, 4), "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | "
      f"pandas {pd.__version__} | Matplotlib {matplotlib.__version__}")

def make_workshop_data(seed=17):
    rng = np.random.default_rng(seed)
    n_machines, n_days = 60, 60
    machine = np.repeat(np.arange(n_machines), n_days)
    day = np.tile(np.arange(n_days), n_machines)
    n = len(day)
    site = np.array(["North", "South", "East"])[machine // 20]
    load = np.clip(rng.normal(58, 14, n), 10, 96)
    peak_idx = rng.choice(n, 110, replace=False)
    load[peak_idx] = rng.uniform(91, 99, len(peak_idx))
    peak = np.zeros(n, dtype=bool)
    peak[peak_idx] = True
    temp = 39 + 0.43 * load + (site == "East") * 5 + rng.normal(0, 4, n)
    vibration = 0.5 + 0.035 * load + rng.normal(0, 0.30, n)
    temp[peak_idx] = rng.uniform(102, 118, len(peak_idx))
    vibration[peak_idx] = rng.uniform(8, 12, len(peak_idx))
    prob = np.where(peak, 0.55, 0.025)
    base = pd.DataFrame({
        "record_id": np.arange(n),
        "machine_id": [f"M{x:03d}" for x in machine],
        "date": pd.Timestamp("2026-01-01") + pd.to_timedelta(day, unit="D"),
        "site": site, "temperature": temp, "temp_unit": "C",
        "vibration_mm_s": vibration, "load_pct": load,
        "failure_next_7d": (rng.random(n) < prob).astype(int)
    })
    truth = pd.DataFrame(index=base.index)
    truth["valid_peak"] = peak
    for col in ["mixed_unit", "invalid_temperature", "invalid_vibration",
                "missing_sensor", "category_defect", "duplicate_export"]:
        truth[col] = False
    pool = rng.permutation(np.flatnonzero(~peak))
    f_idx, t_idx, v_idx = pool[:70], pool[70:120], pool[120:165]
    eligible_east = np.flatnonzero((site == "East") & ~peak)
    cat_idx = rng.choice(np.setdiff1d(eligible_east, pool[:165]), 60, replace=False)
    base.loc[f_idx, "temperature"] = base.loc[f_idx, "temperature"] * 9/5 + 32
    base.loc[f_idx, "temp_unit"] = "F"
    truth.loc[f_idx, "mixed_unit"] = True
    base.loc[t_idx, "temperature"] = 999
    truth.loc[t_idx, "invalid_temperature"] = True
    base.loc[v_idx, "vibration_mm_s"] = -4
    truth.loc[v_idx, "invalid_vibration"] = True
    base.loc[cat_idx[:30], "site"] = " east "
    base.loc[cat_idx[30:], "site"] = "Esat"
    truth.loc[cat_idx, "category_defect"] = True
    sensor_gap = rng.choice(np.flatnonzero((site == "East") & (day >= 40)), 240, replace=False)
    extra_gap = rng.choice(n, 80, replace=False)
    missing_idx = np.union1d(sensor_gap, extra_gap)
    base.loc[missing_idx, "vibration_mm_s"] = np.nan
    truth.loc[missing_idx, "missing_sensor"] = True
    defect_cols = [c for c in truth if c != "valid_peak"]
    good_idx = truth.index[~truth[defect_cols].any(axis=1) & ~peak]
    dup_idx = rng.choice(good_idx, 120, replace=False)
    dup = base.loc[dup_idx].copy()
    dup["record_id"] = np.arange(n, n + len(dup))
    dup_truth = truth.loc[dup_idx].copy()
    dup_truth["duplicate_export"] = True
    raw = pd.concat([base, dup], ignore_index=True)
    audit = pd.concat([truth, dup_truth], ignore_index=True)
    audit["needs_review"] = audit[defect_cols].any(axis=1)
    return raw, audit
raw, audit_key = make_workshop_data()
print(f"Loaded {len(raw):,} rows, {raw.machine_id.nunique()} machines.")
print(raw.head(8).to_string())
profile = pd.DataFrame({"dtype": raw.dtypes.astype(str),
                        "missing_pct": raw.isna().mean().mul(100),
                        "unique_values": raw.nunique()})
print(profile.to_string())
print("Repeated complete rows:", raw.duplicated().sum())
print("Repeated machine–date keys:", raw.duplicated(["machine_id", "date"]).sum())
print(raw["site"].value_counts(dropna=False).rename("rows").to_frame())
print(raw[["temperature", "vibration_mm_s", "load_pct"]].describe())

def quality_checks(df, cfg):
    if not (cfg["temp_min"] < cfg["temp_max"]):
        raise ValueError("Temperature minimum must be below maximum.")
    if cfg["duplicate_key"] not in {"full_row", "machine", "machine_date"}:
        raise ValueError("Use full_row, machine, or machine_date.")
    if cfg["z_limit"] is not None and cfg["z_limit"] <= 0:
        raise ValueError("z_limit must be positive or None.")
    flags = pd.DataFrame(index=df.index)
    temp = df["temperature"].copy()
    if cfg["respect_units"]:
        fahrenheit = df["temp_unit"].eq("F")
        temp.loc[fahrenheit] = (temp.loc[fahrenheit] - 32) * 5/9
        flags["unit_normalisation"] = df["temp_unit"].ne("C")
    flags["temperature_range"] = ~temp.between(cfg["temp_min"], cfg["temp_max"]) & temp.notna()
    flags["vibration_range"] = ~df["vibration_mm_s"].between(0, 18) & df["vibration_mm_s"].notna()
    if cfg["check_missing"]:
        flags["missing_sensor"] = df[["temperature", "vibration_mm_s"]].isna().any(axis=1)
    if cfg["check_categories"]:
        flags["site_format"] = ~df["site"].isin(["North", "South", "East"])
    key = {"full_row": None, "machine": ["machine_id"],
           "machine_date": ["machine_id", "date"]}[cfg["duplicate_key"]]
    flags["repeated_record"] = df.duplicated(subset=key, keep="first")
    if cfg["z_limit"] is not None:
        sd = temp.std(ddof=0)
        z = (temp - temp.mean()).abs() / sd if sd > 0 else temp * 0
        flags["statistical_outlier"] = z.gt(cfg["z_limit"])
    return flags.fillna(False)


def score_checks(flags):
    pred = flags.any(axis=1)
    truth = audit_key.loc[flags.index, "needs_review"]
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    rare_valid = audit_key.loc[flags.index, "valid_peak"] & ~truth
    return {"flagged": int(pred.sum()), "precision": precision, "recall": recall,
            "false_positives": fp, "missed_issues": fn,
            "valid_peaks_flagged": int((pred & rare_valid).sum())}

def inspect_checks(cfg):
    flags = quality_checks(raw, cfg)
    print(pd.Series(score_checks(flags), name="value").to_frame())
    print(flags.sum().sort_values(ascending=False).rename("flags").to_frame())
    print("Counts overlap: one row can fail several checks.")
    print(raw.loc[flags.any(axis=1)].head(6))
    return flags

def repair_data(df, missing_policy="leave"):
    if missing_policy not in {"leave", "drop", "median"}:
        raise ValueError("Use leave, drop, or median.")
    out = df.copy(deep=True)
    steps = [{"step": "Raw", "rows_remaining": len(out)}]
    is_f = out["temp_unit"].eq("F")
    out.loc[is_f, "temperature"] = (out.loc[is_f, "temperature"] - 32) * 5/9
    out.loc[is_f, "temp_unit"] = "C"
    out["site"] = out["site"].str.strip().str.title()
    out = out.drop_duplicates(["machine_id", "date"], keep="first").copy()
    steps.append({"step": "Deduplicate expected observation key", "rows_remaining": len(out)})
    invalid = (~out["temperature"].between(0, 130) & out["temperature"].notna())
    invalid |= (~out["vibration_mm_s"].between(0, 18) & out["vibration_mm_s"].notna())
    invalid |= ~out["site"].isin(["North", "South", "East"])
    invalid |= out["temp_unit"].ne("C")
    quarantine = out.loc[invalid].copy()
    out = out.loc[~invalid].copy()
    steps.append({"step": "Quarantine invalid / unresolved rows", "rows_remaining": len(out)})
    out["vibration_was_missing"] = out["vibration_mm_s"].isna()
    if missing_policy == "drop":
        out = out.dropna(subset=["vibration_mm_s"]).copy()
    elif missing_policy == "median":
        medians = out.groupby("site")["vibration_mm_s"].transform("median")
        out["vibration_mm_s"] = out["vibration_mm_s"].fillna(medians)
    steps.append({"step": f"Missing policy: {missing_policy}", "rows_remaining": len(out)})
    return out, quarantine, pd.DataFrame(steps)

def sample_for_plot(data, n, mode="random", seed=42):
    if not isinstance(n, int) or n < 1:
        raise ValueError("Plot sample size must be a positive integer.")
    n = min(n, len(data))
    if mode == "first":
        return data.head(n)
    if mode == "random":
        return data.sample(n=n, random_state=seed)
    if mode == "by_site":
        # Proportional allocation, with exact total n.
        sizes = data.groupby("site").size()
        ideal = sizes / sizes.sum() * n
        allocation = np.floor(ideal).astype(int)
        remainder = n - int(allocation.sum())
        for site in (ideal - allocation).sort_values(ascending=False).index[:remainder]:
            allocation.loc[site] += 1
        parts = [data.loc[data.site.eq(site)].sample(n=int(k), random_state=seed)
                 for site, k in allocation.items() if k > 0]
        return pd.concat(parts)
    raise ValueError("Use first, random, or by_site.")

CHECK = {
    "temp_min": 0,
    "temp_max": 1200,          
    "respect_units": True,  
    "check_missing": True,  
    "check_categories": False,
    "duplicate_key": "full_row",
    "z_limit": 6          
}

weak = {"temp_min": 0, "temp_max": 1200, "respect_units": False,
        "check_missing": False, "check_categories": False,
        "duplicate_key": "full_row", "z_limit": None}
aggressive = {**weak, "temp_max": 85, "duplicate_key": "machine", "z_limit": 2}
comparison = pd.DataFrame({
    "Weak": score_checks(quality_checks(raw, weak)),
    "Aggressive": score_checks(quality_checks(raw, aggressive)),
    "Your settings": score_checks(quality_checks(raw, CHECK))
}).T
print(comparison)

analysis_base, quarantine, _ = repair_data(raw, "leave")

MISSING_POLICY = "median"

clean, quarantine, cleaning_log = repair_data(raw, MISSING_POLICY)
print(cleaning_log)
counts = analysis_base.groupby("site").size().rename("before_missing_policy").to_frame()
counts["after_missing_policy"] = clean.groupby("site").size()
counts["retained_pct"] = counts["after_missing_policy"].div(counts["before_missing_policy"]).mul(100)
print(counts)
print("Unresolved / invalid rows quarantined:", len(quarantine))
print("Remaining missing vibration values:", clean.vibration_mm_s.isna().sum())
print("Quarantine is retained separately. raw has not been changed.")

weekly = (analysis_base.assign(week=analysis_base["date"].dt.to_period("W").dt.start_time,
                               missing=analysis_base["vibration_mm_s"].isna())
          .groupby(["week", "site"])["missing"].agg(["mean", "size"]))
rates = weekly["mean"].unstack("site").mul(100)
fig, ax = plt.subplots(figsize=(10, 4))
for site, marker in zip(rates.columns, ["o", "s", "^"]):
    ax.plot(rates.index, rates[site], marker=marker, label=site)
ax.set(title="Missing vibration by site and week, before missingness treatment",
       ylabel="Missing readings (%)", xlabel="Week starting", ylim=(0, 100))
ax.legend(title="Site")
fig.autofmt_xdate(); plt.tight_layout(); plt.show()
print(weekly["size"].unstack("site").rename_axis("Week starting"))

BINS = 60                    
TEMP_RANGE = (40, 90)        

if not isinstance(BINS, int) or not 2 <= BINS <= 150:
    raise ValueError("Choose an integer BINS between 2 and 150.")
if len(TEMP_RANGE) != 2 or TEMP_RANGE[0] >= TEMP_RANGE[1]:
    raise ValueError("TEMP_RANGE must contain an increasing pair.")
t = analysis_base["temperature"].dropna()
inside = t.between(*TEMP_RANGE)
fig, ax = plt.subplots()
ax.hist(t, bins=BINS, range=TEMP_RANGE, color="#0076A8", edgecolor="white")
ax.set(title=f"Temperature distribution: {inside.sum():,} shown, {(~inside).sum():,} outside range",
       xlabel="Temperature (°C)", ylabel="Number of observations", xlim=TEMP_RANGE)
plt.tight_layout(); plt.show()
print("Total non-missing temperatures:", len(t))

PLOT_N = 4000                 
ALPHA = 0.15                 
SAMPLE_MODE = "by_site"       
COLOUR_BY = "failure_next_7d"           
PLOT_SEED = 42

if not 0 < ALPHA <= 1:
    raise ValueError("ALPHA must be greater than 0 and at most 1.")
if COLOUR_BY not in {"site", "failure_next_7d", None}:
    raise ValueError("Unsupported colour variable.")
plot_population = analysis_base.dropna(subset=["temperature", "vibration_mm_s"])
plot_sample = sample_for_plot(plot_population, PLOT_N, SAMPLE_MODE, PLOT_SEED)
fig, ax = plt.subplots()
if COLOUR_BY is None:
    ax.scatter(plot_sample.temperature, plot_sample.vibration_mm_s,
               s=22, alpha=ALPHA, color="#0076A8")
else:
    for (name, group), colour, marker in zip(
            plot_sample.groupby(COLOUR_BY), ["#0076A8", "#B85C00", "#007F78"], ["o", "s", "^"]):
        ax.scatter(group.temperature, group.vibration_mm_s, s=24, alpha=ALPHA,
                   color=colour, marker=marker, label=str(name))
    ax.legend(title=COLOUR_BY)
ax.set(title=f"{SAMPLE_MODE} sample: {len(plot_sample):,} / {len(plot_population):,} complete observations",
       xlabel="Temperature (°C)", ylabel="Vibration (mm/s)")
plt.tight_layout(); plt.show()
representation = pd.concat([
    plot_population.site.value_counts(normalize=True).rename("population_share"),
    plot_sample.site.value_counts(normalize=True).rename("sample_share")], axis=1).fillna(0)
print(representation)
print("High-temperature observations shown:", plot_sample.temperature.gt(100).sum())

GRID_SIZE = 60               
LOG_COUNTS = False            

if not isinstance(GRID_SIZE, int) or not 5 <= GRID_SIZE <= 100:
    raise ValueError("GRID_SIZE must be an integer from 5 to 100.")
fig, ax = plt.subplots()
hb = ax.hexbin(plot_population.temperature, plot_population.vibration_mm_s,
               gridsize=GRID_SIZE, mincnt=1, cmap="viridis",
               bins="log" if LOG_COUNTS else None)
fig.colorbar(hb, ax=ax, label="Observations per hexagon" + (" (log colour scale)" if LOG_COUNTS else ""))
ax.set(title=f"All {len(plot_population):,} complete observations; grid size = {GRID_SIZE}",
       xlabel="Temperature (°C)", ylabel="Vibration (mm/s)")
plt.tight_layout(); plt.show()

ZERO_BASELINE = True

site_summary = analysis_base.groupby("site")["failure_next_7d"].agg(["mean", "sum", "count"])
site_summary = site_summary.rename(columns={"mean": "rate", "sum": "failures", "count": "observations"})
rate_pct = site_summary.rate.mul(100)
fig, ax = plt.subplots()
bars = ax.bar(site_summary.index, rate_pct, color="#0076A8")
if ZERO_BASELINE:
    ax.set_ylim(0, max(rate_pct.max() * 1.30, 1))
else:
    ax.set_ylim(max(0, rate_pct.min() - 0.15), rate_pct.max() + 0.35)
for bar, (_, row) in zip(bars, site_summary.iterrows()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f"{row.rate*100:.2f}%\nn={int(row.observations):,}", ha="center", fontsize=10)
ax.set(title="Historical failure outcomes by site" + ("" if ZERO_BASELINE else " — truncated axis"),
       xlabel="Site", ylabel="Observed failure outcomes (%)")
plt.tight_layout(); plt.show()
print(site_summary)
print(f"Largest minus smallest rate: {rate_pct.max()-rate_pct.min():.2f} percentage points")

BENCHMARK_MULTIPLIER = 30    

if not isinstance(BENCHMARK_MULTIPLIER, int) or not 1 <= BENCHMARK_MULTIPLIER <= 30:
    raise ValueError("Use a multiplier from 1 to 30.")
bench = pd.concat([plot_population[["temperature", "vibration_mm_s"]]] * BENCHMARK_MULTIPLIER,
                  ignore_index=True)
results = []
for kind in ["All points", "Random 1,000", "Full-data hexbin"]:
    t0 = perf_counter()
    shown = bench.sample(n=min(1000, len(bench)), random_state=42) if kind == "Random 1,000" else bench
    fig, ax = plt.subplots(figsize=(6, 3))
    if kind == "Full-data hexbin":
        ax.hexbin(shown.temperature, shown.vibration_mm_s, gridsize=25, mincnt=1)
    else:
        ax.scatter(shown.temperature, shown.vibration_mm_s, s=8, alpha=0.3)
    fig.canvas.draw()      
    seconds = perf_counter() - t0
    plt.close(fig)
    results.append({"method": kind, "input_rows": len(bench), "rows_processed": len(shown),
                    "selection_and_render_seconds": seconds})
print(pd.DataFrame(results))
print("One run per method. Cache, backend and machine load affect these timings.")

EXTENSION_N = 500             
REPEATS = 500   

if not isinstance(REPEATS, int) or not 10 <= REPEATS <= 500:
    raise ValueError("REPEATS must be an integer from 10 to 500.")
counts = [int(sample_for_plot(plot_population, EXTENSION_N, "random", seed)
              .temperature.gt(100).sum()) for seed in range(REPEATS)]
print(f"Samples with no high-temperature observations: {np.mean(np.array(counts)==0):.1%}")
print(f"High-temperature share of the complete-case population: {plot_population.temperature.gt(100).mean():.1%}")
fig, ax = plt.subplots()
ax.hist(counts, bins=np.arange(min(counts)-0.5, max(counts)+1.5, 1),
        color="#0076A8", edgecolor="white")
ax.set(title=f"{REPEATS} random samples of {min(EXTENSION_N, len(plot_population))} observations",
       xlabel="High-temperature observations in sample", ylabel="Number of samples")
plt.tight_layout(); plt.show()         