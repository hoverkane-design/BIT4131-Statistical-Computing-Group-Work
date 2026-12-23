# BIT 4131: Statistical Computing and Reporting — Master Analysis & Plot Generator
# Computes exact statistical outputs and high-resolution plots for Topics 3, 4, 5, 6, and 8
# using 100% real-world empirical datasets with numpy, pandas, scipy.stats, and matplotlib.

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = r"C:\Users\Alex\BIT4131-Statistical-Computing-Group-Work"
DATA_DIR = os.path.join(REPO_DIR, "data")
FIG_DIR = os.path.join(REPO_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.family"] = "serif"


def fit_ols_exact(X: np.ndarray, y: np.ndarray):
    # Exact matrix OLS solver: beta_hat = (X^T X)^(-1) X^T y
    n, k = X.shape
    df_resid = n - k
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (rss / tss)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    sigma2 = rss / df_resid
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=df_resid))
    f_stat = ((tss - rss) / (k - 1)) / sigma2
    f_pval = 1.0 - stats.f.cdf(f_stat, k - 1, df_resid)
    return {
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p": p_vals,
        "r2": r2,
        "adj_r2": adj_r2,
        "f_stat": float(f_stat),
        "f_pval": float(f_pval),
        "y_hat": y_hat,
        "resid": resid,
    }


def run_and_save_all_topics():
    results_summary = {}

    # Topic 3: Probability Distributions (Real NYC Air Quality Wind Speed & Ozone Data)
    df_air = pd.read_csv(os.path.join(DATA_DIR, "topic3_airquality_wind_ozone_real.csv"))
    wind = df_air["Wind"].dropna().values.astype(float)
    ozone = df_air["Ozone"].dropna().values.astype(float)

    norm_mu, norm_sd = stats.norm.fit(wind)
    gamma_a, gamma_loc, gamma_scale = stats.gamma.fit(wind, floc=0)
    weib_c, weib_loc, weib_scale = stats.weibull_min.fit(wind, floc=0)
    logn_s, logn_loc, logn_scale = stats.lognorm.fit(ozone, floc=0)
    oz_gamma_a, oz_gamma_loc, oz_gamma_scale = stats.gamma.fit(ozone, floc=0)
    oz_norm_mu, oz_norm_sd = stats.norm.fit(ozone)

    ks_norm = stats.kstest(wind, "norm", args=(norm_mu, norm_sd))
    ks_gamma = stats.kstest(wind, "gamma", args=(gamma_a, gamma_loc, gamma_scale))
    ks_weib = stats.kstest(wind, "weibull_min", args=(weib_c, weib_loc, weib_scale))

    ll_oz_norm = float(np.sum(stats.norm.logpdf(ozone, oz_norm_mu, oz_norm_sd)))
    ll_oz_gamma = float(np.sum(stats.gamma.logpdf(ozone, oz_gamma_a, loc=0, scale=oz_gamma_scale)))
    ll_oz_logn = float(np.sum(stats.lognorm.logpdf(ozone, logn_s, loc=0, scale=logn_scale)))

    results_summary["topic3"] = {
        "n_wind": int(len(wind)),
        "n_ozone": int(len(ozone)),
        "wind_norm_mu": float(norm_mu),
        "wind_norm_sd": float(norm_sd),
        "wind_gamma_shape": float(gamma_a),
        "wind_gamma_scale": float(gamma_scale),
        "wind_weibull_shape": float(weib_c),
        "wind_weibull_scale": float(weib_scale),
        "wind_ks_norm_p": float(ks_norm.pvalue),
        "wind_ks_gamma_p": float(ks_gamma.pvalue),
        "wind_ks_weib_p": float(ks_weib.pvalue),
        "ozone_logn_s": float(logn_s),
        "ozone_logn_scale": float(logn_scale),
        "ozone_gamma_shape": float(oz_gamma_a),
        "ozone_gamma_scale": float(oz_gamma_scale),
        "ll_oz_norm": ll_oz_norm,
        "ll_oz_gamma": ll_oz_gamma,
        "ll_oz_logn": ll_oz_logn,
        "prob_wind_gt_12": float(1.0 - stats.weibull_min.cdf(12.0, weib_c, loc=0, scale=weib_scale)),
        "prob_ozone_gt_60": float(1.0 - stats.gamma.cdf(60.0, oz_gamma_a, loc=0, scale=oz_gamma_scale)),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=220)
    xw = np.linspace(0.5, 22.0, 250)
    ax1.hist(wind, bins=14, density=True, color="#d9d9d9", edgecolor="black", alpha=0.85, label="Observed Wind (mph)")
    ax1.plot(xw, stats.norm.pdf(xw, norm_mu, norm_sd), "k--", lw=1.6, label=f"Normal (mu={norm_mu:.2f}, sd={norm_sd:.2f})")
    ax1.plot(xw, stats.gamma.pdf(xw, gamma_a, loc=0, scale=gamma_scale), "b-", lw=1.8, label=f"Gamma (a={gamma_a:.2f}, b={gamma_scale:.2f})")
    ax1.plot(xw, stats.weibull_min.pdf(xw, weib_c, loc=0, scale=weib_scale), "r-.", lw=1.8, label=f"Weibull (c={weib_c:.2f}, s={weib_scale:.2f})")
    ax1.set_title("A. Fitted Probability Distributions: Wind Speed (N=153)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Daily Wind Speed (mph)", fontsize=9.5)
    ax1.set_ylabel("Probability Density f(x)", fontsize=9.5)
    ax1.legend(fontsize=8)
    ax1.grid(linestyle=":", alpha=0.6)

    xo = np.linspace(1.0, 175.0, 250)
    ax2.hist(ozone, bins=16, density=True, color="#d9d9d9", edgecolor="black", alpha=0.85, label="Observed Ozone (ppb)")
    ax2.plot(xo, stats.norm.pdf(xo, oz_norm_mu, oz_norm_sd), "k--", lw=1.6, label=f"Normal (LL={ll_oz_norm:.1f})")
    ax2.plot(xo, stats.gamma.pdf(xo, oz_gamma_a, loc=0, scale=oz_gamma_scale), "b-", lw=1.8, label=f"Gamma (LL={ll_oz_gamma:.1f})")
    ax2.plot(xo, stats.lognorm.pdf(xo, logn_s, loc=0, scale=logn_scale), "r-.", lw=1.8, label=f"Lognormal (LL={ll_oz_logn:.1f})")
    ax2.set_title("B. Right-Skewed Ozone Concentrations & Fitted Curves (N=116)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Ground-Level Ozone Concentration (ppb)", fontsize=9.5)
    ax2.set_ylabel("Probability Density f(x)", fontsize=9.5)
    ax2.legend(fontsize=8)
    ax2.grid(linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topic3_distributions.png"), dpi=220)
    plt.close(fig)

    # Topic 4: Sampling Distributions and Central Limit Theorem (Real Diamonds Price Dataset, N=53,940)
    df_dia = pd.read_csv(os.path.join(DATA_DIR, "topic4_diamonds_prices_clt_real.csv"))
    prices = df_dia["price"].dropna().values.astype(float)
    pop_mean = float(np.mean(prices))
    pop_sd = float(np.std(prices, ddof=0))
    pop_skew = float(stats.skew(prices))

    np.random.seed(4131)
    sample_sizes = [5, 15, 30, 100]
    B = 2000
    clt_stats = {}
    sampled_means = {}
    for n in sample_sizes:
        idx = np.random.randint(0, len(prices), size=(B, n))
        s_means = np.mean(prices[idx], axis=1)
        sampled_means[n] = s_means
        clt_stats[str(n)] = {
            "mean_of_means": float(np.mean(s_means)),
            "empirical_se": float(np.std(s_means, ddof=1)),
            "theoretical_se": float(pop_sd / np.sqrt(n)),
            "skewness": float(stats.skew(s_means)),
        }
    results_summary["topic4"] = {
        "N_pop": int(len(prices)),
        "pop_mean": pop_mean,
        "pop_sd": pop_sd,
        "pop_skew": pop_skew,
        "clt_by_n": clt_stats,
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=220)
    ax_list = axes.flatten()
    for i, n in enumerate(sample_sizes):
        ax = ax_list[i]
        sm_arr = sampled_means[n]
        theo_se = pop_sd / np.sqrt(n)
        st = clt_stats[str(n)]
        ax.hist(sm_arr, bins=32, density=True, color="#d9d9d9", edgecolor="black", alpha=0.85, label=f"Empirical Means (n={n})")
        xg = np.linspace(sm_arr.min(), sm_arr.max(), 200)
        ax.plot(xg, stats.norm.pdf(xg, pop_mean, theo_se), "r-", lw=2.0, label=f"CLT Normal N({pop_mean:.0f}, {theo_se:.1f}^2)")
        ax.axvline(pop_mean, color="black", linestyle="--", lw=1.3)
        ax.set_title(
            f"Sample Size n = {n} | Emp SE = ${st['empirical_se']:.1f} (Theo = ${theo_se:.1f}) | Skew = {st['skewness']:.2f}",
            fontsize=9.2, fontweight="bold"
        )
        ax.set_xlabel("Sample Mean Diamond Price (USD)", fontsize=8.8)
        ax.set_ylabel("Density", fontsize=8.8)
        ax.legend(fontsize=7.8)
        ax.grid(linestyle=":", alpha=0.6)
    plt.suptitle(
        f"Central Limit Theorem Convergence on Real Right-Skewed Diamond Prices (N=53,940, Pop Mean=${pop_mean:.2f}, Pop Skew={pop_skew:.2f})",
        fontsize=10.5, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topic4_clt_convergence.png"), dpi=220)
    plt.close(fig)

    # Topic 5: Confidence Intervals (Real Baystate Medical Center Infant Birthweight Dataset, N=189)
    df_bwt = pd.read_csv(os.path.join(DATA_DIR, "topic5_birthwt_clinical_real.csv"))
    bwt_all = df_bwt["bwt"].values.astype(float)
    bwt_nonsmoke = df_bwt[df_bwt["smoke"] == 0]["bwt"].values.astype(float)
    bwt_smoke = df_bwt[df_bwt["smoke"] == 1]["bwt"].values.astype(float)

    def compute_ci_bundle(arr, seed=4131):
        n = len(arr)
        mean_val = float(np.mean(arr))
        sd_val = float(np.std(arr, ddof=1))
        se_val = sd_val / np.sqrt(n)
        ci90 = stats.t.interval(0.90, df=n - 1, loc=mean_val, scale=se_val)
        ci95 = stats.t.interval(0.95, df=n - 1, loc=mean_val, scale=se_val)
        ci99 = stats.t.interval(0.99, df=n - 1, loc=mean_val, scale=se_val)
        rng = np.random.default_rng(seed)
        boot_idx = rng.integers(0, n, size=(10000, n))
        boot_means = np.mean(arr[boot_idx], axis=1)
        boot95 = (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))
        return {
            "n": int(n),
            "mean": mean_val,
            "sd": sd_val,
            "se": float(se_val),
            "ci90": [float(ci90[0]), float(ci90[1])],
            "ci95": [float(ci95[0]), float(ci95[1])],
            "ci99": [float(ci99[0]), float(ci99[1])],
            "boot95": list(boot95),
            "boot_means": boot_means,
        }

    ci_all = compute_ci_bundle(bwt_all, 101)
    ci_ns = compute_ci_bundle(bwt_nonsmoke, 102)
    ci_sm = compute_ci_bundle(bwt_smoke, 103)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=220)
    groups = ["All Newborns\n(n=189)", "Non-Smoking Mothers\n(n=115)", "Smoking Mothers\n(n=74)"]
    bundles = [ci_all, ci_ns, ci_sm]
    y_pos = np.arange(len(groups))
    for idx, b in enumerate(bundles):
        ax1.errorbar(b["mean"], idx + 0.12, xerr=[[b["mean"] - b["ci99"][0]], [b["ci99"][1] - b["mean"]]],
                     fmt="o", color="#888888", capsize=4, lw=1.4, label="99% t-CI" if idx == 0 else "")
        ax1.errorbar(b["mean"], idx, xerr=[[b["mean"] - b["ci95"][0]], [b["ci95"][1] - b["mean"]]],
                     fmt="s", color="black", capsize=5, lw=2.2, label="95% t-CI" if idx == 0 else "")
        ax1.errorbar(b["mean"], idx - 0.12, xerr=[[b["mean"] - b["ci90"][0]], [b["ci90"][1] - b["mean"]]],
                     fmt="^", color="#1f4e78", capsize=4, lw=1.6, label="90% t-CI" if idx == 0 else "")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(groups, fontsize=9)
    ax1.set_xlabel("Infant Birth Weight (grams)", fontsize=9.5)
    ax1.set_title("A. 90%, 95%, and 99% Confidence Intervals by Group", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="lower left")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)

    ax2.hist(ci_all["boot_means"], bins=35, density=True, color="#d9d9d9", edgecolor="black", alpha=0.85, label="10,000 Bootstrap Means")
    ax2.axvline(ci_all["mean"], color="black", lw=2.0, label=f"Point Estimate = {ci_all['mean']:.1f} g")
    ax2.axvline(ci_all["boot95"][0], color="red", linestyle="--", lw=1.8, label=f"95% Boot Lower = {ci_all['boot95'][0]:.1f} g")
    ax2.axvline(ci_all["boot95"][1], color="red", linestyle="--", lw=1.8, label=f"95% Boot Upper = {ci_all['boot95'][1]:.1f} g")
    ax2.set_title("B. Bootstrap Sampling Distribution & 95% CI (n=189)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Bootstrap Sample Mean Birth Weight (grams)", fontsize=9.5)
    ax2.set_ylabel("Density", fontsize=9.5)
    ax2.legend(fontsize=8)
    ax2.grid(linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topic5_confidence_intervals.png"), dpi=220)
    plt.close(fig)

    for b in bundles:
        del b["boot_means"]
    results_summary["topic5"] = {"all": ci_all, "nonsmoke": ci_ns, "smoke": ci_sm}

    # Topic 6: Hypothesis Testing (Real US EPA Automotive Fuel Economy MPG Dataset, N=398)
    df_mpg = pd.read_csv(os.path.join(DATA_DIR, "topic6_auto_mpg_engines_real.csv"))
    mpg_all = df_mpg["mpg"].dropna().values.astype(float)
    mpg_4cyl = df_mpg[df_mpg["cylinders"] == 4]["mpg"].dropna().values.astype(float)
    mpg_68cyl = df_mpg[df_mpg["cylinders"].isin([6, 8])]["mpg"].dropna().values.astype(float)
    mpg_usa = df_mpg[df_mpg["origin"] == "usa"]["mpg"].dropna().values.astype(float)
    mpg_jpn = df_mpg[df_mpg["origin"] == "japan"]["mpg"].dropna().values.astype(float)
    mpg_eur = df_mpg[df_mpg["origin"] == "europe"]["mpg"].dropna().values.astype(float)

    t1_stat, t1_p_two = stats.ttest_1samp(mpg_all, popmean=22.0)
    t1_p_one = float(t1_p_two / 2.0)
    t2_stat, t2_p = stats.ttest_ind(mpg_4cyl, mpg_68cyl, equal_var=False)
    levene_stat, levene_p = stats.levene(mpg_4cyl, mpg_68cyl)
    f_stat, f_p = stats.f_oneway(mpg_usa, mpg_jpn, mpg_eur)

    results_summary["topic6"] = {
        "n_total": int(len(mpg_all)),
        "mean_all": float(np.mean(mpg_all)),
        "sd_all": float(np.std(mpg_all, ddof=1)),
        "t1_stat": float(t1_stat),
        "t1_p_one_sided": t1_p_one,
        "n_4cyl": int(len(mpg_4cyl)),
        "mean_4cyl": float(np.mean(mpg_4cyl)),
        "sd_4cyl": float(np.std(mpg_4cyl, ddof=1)),
        "n_68cyl": int(len(mpg_68cyl)),
        "mean_68cyl": float(np.mean(mpg_68cyl)),
        "sd_68cyl": float(np.std(mpg_68cyl, ddof=1)),
        "t2_welch_stat": float(t2_stat),
        "t2_welch_p": float(t2_p),
        "levene_stat": float(levene_stat),
        "levene_p": float(levene_p),
        "anova_f_stat": float(f_stat),
        "anova_f_p": float(f_p),
        "mean_usa": float(np.mean(mpg_usa)),
        "mean_jpn": float(np.mean(mpg_jpn)),
        "mean_eur": float(np.mean(mpg_eur)),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=220)
    bp1 = ax1.boxplot([mpg_4cyl, mpg_68cyl], tick_labels=["4-Cylinder Engines\n(n=204)", "6 & 8-Cylinder Engines\n(n=187)"],
                      patch_artist=True, widths=0.45)
    for box in bp1["boxes"]:
        box.set(facecolor="#d9d9d9", edgecolor="black", linewidth=1.4)
    for med in bp1["medians"]:
        med.set(color="red", linewidth=2.0)
    ax1.set_title(f"A. Welch Two-Sample t-Test: t = {t2_stat:.2f}, p = {t2_p:.2e}", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Fuel Efficiency (Miles Per Gallon - MPG)", fontsize=9.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    bp2 = ax2.boxplot([mpg_usa, mpg_eur, mpg_jpn], tick_labels=["USA\n(n=249)", "Europe\n(n=70)", "Japan\n(n=79)"],
                      patch_artist=True, widths=0.45)
    for box in bp2["boxes"]:
        box.set(facecolor="#d9d9d9", edgecolor="black", linewidth=1.4)
    for med in bp2["medians"]:
        med.set(color="red", linewidth=2.0)
    ax2.set_title(f"B. One-Way ANOVA by Origin: F = {f_stat:.2f}, p = {f_p:.2e}", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Fuel Efficiency (MPG)", fontsize=9.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topic6_hypothesis_testing.png"), dpi=220)
    plt.close(fig)

    # Topic 8: Linear Regression and Least Squares (Babikian et al. 2002 Real Aircraft & Jet Engine Efficiency)
    df_tsfc = pd.read_csv(os.path.join(DATA_DIR, "topic8_jet_engine_tsfc_real.csv"))
    df_eu = pd.read_csv(os.path.join(DATA_DIR, "topic8_aircraft_energy_use_real.csv"))
    df_eu_models = df_eu[df_eu["Aircraft_Type"].isin(["Large Aircraft", "Regional Aircraft"])].copy()

    # Model 1: Simple OLS on Jet Engine Cruise TSFC [mg/(N*s)] vs Year (N = 62)
    X_tsfc = np.column_stack([np.ones(len(df_tsfc)), df_tsfc["Year"].values.astype(float)])
    y_tsfc = df_tsfc["TSFC_Cruise_mg_per_Ns"].values.astype(float)
    ols_tsfc = fit_ols_exact(X_tsfc, y_tsfc)

    # Model 2: Multiple OLS on Jet Engine TSFC controlling for Propulsion Class (Large Jets, Regional Jets, Turboprops)
    is_reg_jet = (df_tsfc["Aircraft_Type"] == "Regional Jets").astype(float).values
    is_turboprop = (df_tsfc["Aircraft_Type"] == "Turboprops").astype(float).values
    X_multi = np.column_stack([np.ones(len(df_tsfc)), df_tsfc["Year"].values.astype(float), is_reg_jet, is_turboprop])
    ols_tsfc_multi = fit_ols_exact(X_multi, y_tsfc)

    # Model 3: Simple OLS on Commercial Aircraft Energy Usage EU [MJ/ASK] vs Year (N = 82 aircraft models)
    X_eu = np.column_stack([np.ones(len(df_eu_models)), df_eu_models["Year"].values.astype(float)])
    y_eu = df_eu_models["EU_MJ_per_ASK"].values.astype(float)
    ols_eu = fit_ols_exact(X_eu, y_eu)

    results_summary["topic8"] = {
        "n_tsfc": int(len(df_tsfc)),
        "tsfc_b0": float(ols_tsfc["beta"][0]),
        "tsfc_b1": float(ols_tsfc["beta"][1]),
        "tsfc_se_b1": float(ols_tsfc["se"][1]),
        "tsfc_t_b1": float(ols_tsfc["t"][1]),
        "tsfc_p_b1": float(ols_tsfc["p"][1]),
        "tsfc_r2": float(ols_tsfc["r2"]),
        "tsfc_adj_r2": float(ols_tsfc["adj_r2"]),
        "tsfc_f_stat": float(ols_tsfc["f_stat"]),
        "tsfc_multi_b0": float(ols_tsfc_multi["beta"][0]),
        "tsfc_multi_b1_year": float(ols_tsfc_multi["beta"][1]),
        "tsfc_multi_se_year": float(ols_tsfc_multi["se"][1]),
        "tsfc_multi_t_year": float(ols_tsfc_multi["t"][1]),
        "tsfc_multi_p_year": float(ols_tsfc_multi["p"][1]),
        "tsfc_multi_b2_regjet": float(ols_tsfc_multi["beta"][2]),
        "tsfc_multi_b3_turboprop": float(ols_tsfc_multi["beta"][3]),
        "tsfc_multi_r2": float(ols_tsfc_multi["r2"]),
        "tsfc_multi_adj_r2": float(ols_tsfc_multi["adj_r2"]),
        "tsfc_multi_f_stat": float(ols_tsfc_multi["f_stat"]),
        "n_eu_models": int(len(df_eu_models)),
        "eu_b0": float(ols_eu["beta"][0]),
        "eu_b1": float(ols_eu["beta"][1]),
        "eu_se_b1": float(ols_eu["se"][1]),
        "eu_t_b1": float(ols_eu["t"][1]),
        "eu_p_b1": float(ols_eu["p"][1]),
        "eu_r2": float(ols_eu["r2"]),
        "eu_adj_r2": float(ols_eu["adj_r2"]),
        "eu_f_stat": float(ols_eu["f_stat"]),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), dpi=220)
    axA = axes[0, 0]
    markers = {"Large Jets": ("o", "black"), "Regional Jets": ("s", "#1f4e78"), "Turboprops": ("^", "#666666")}
    for atype, (mk, col) in markers.items():
        sub = df_tsfc[df_tsfc["Aircraft_Type"] == atype]
        axA.scatter(sub["Year"], sub["TSFC_Cruise_mg_per_Ns"], marker=mk, color=col, s=38, alpha=0.85, label=f"{atype} (n={len(sub)})")
    yr_grid = np.linspace(1958, 2003, 100)
    axA.plot(yr_grid, ols_tsfc["beta"][0] + ols_tsfc["beta"][1] * yr_grid, "r-", lw=2.2,
             label=f"Pooled OLS (b1={ols_tsfc['beta'][1]:.3f}, p={ols_tsfc['p'][1]:.2e})")
    axA.set_title("A. Jet Engine Specific Fuel Consumption (TSFC) vs. Year (N=62)", fontsize=9.8, fontweight="bold")
    axA.set_xlabel("Aircraft / Engine Introduction Year", fontsize=9)
    axA.set_ylabel("Cruise TSFC [mg / (N*s)] (Lower = More Efficient)", fontsize=9)
    axA.legend(fontsize=7.8)
    axA.grid(linestyle=":", alpha=0.6)

    axB = axes[0, 1]
    for atype, (mk, col) in [("Large Aircraft", ("o", "black")), ("Regional Aircraft", ("s", "#1f4e78"))]:
        sub = df_eu_models[df_eu_models["Aircraft_Type"] == atype]
        axB.scatter(sub["Year"], sub["EU_MJ_per_ASK"], marker=mk, color=col, s=38, alpha=0.85, label=f"{atype} (n={len(sub)})")
    axB.plot(yr_grid, ols_eu["beta"][0] + ols_eu["beta"][1] * yr_grid, "r-", lw=2.2,
             label=f"OLS Fit: EU = {ols_eu['beta'][0]:.1f} {ols_eu['beta'][1]:.4f}*Year (R^2={ols_eu['r2']:.3f})")
    axB.set_title("B. Commercial Aircraft Energy Usage (MJ/ASK) vs. Year (N=82)", fontsize=9.8, fontweight="bold")
    axB.set_xlabel("Certification / Introduction Year", fontsize=9)
    axB.set_ylabel("Energy Usage [MJ / Seat-km] (Lower = Better)", fontsize=9)
    axB.legend(fontsize=7.8)
    axB.grid(linestyle=":", alpha=0.6)

    axC = axes[1, 0]
    fitted_vals = ols_tsfc_multi["y_hat"]
    resid_vals = ols_tsfc_multi["resid"]
    axC.scatter(fitted_vals, resid_vals, color="black", marker="o", s=35, alpha=0.8)
    axC.axhline(0.0, color="red", linestyle="--", lw=1.6)
    axC.set_title(f"C. Residuals vs. Fitted Values (Multi-OLS R^2 = {ols_tsfc_multi['r2']:.3f})", fontsize=9.8, fontweight="bold")
    axC.set_xlabel("Fitted Cruise TSFC [mg / (N*s)]", fontsize=9)
    axC.set_ylabel("OLS Residual e_i = y_i - y_hat_i", fontsize=9)
    axC.grid(linestyle=":", alpha=0.6)

    axD = axes[1, 1]
    stats.probplot(resid_vals, dist="norm", plot=axD)
    axD.set_title("D. Normal Q-Q Plot of Jet Engine TSFC Regression Residuals", fontsize=9.8, fontweight="bold")
    axD.grid(linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "topic8_jet_engine_regression.png"), dpi=220)
    plt.close(fig)

    with open(os.path.join(REPO_DIR, "statistical_outputs_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print("All 5 topics computed and saved successfully.")
    print(json.dumps(results_summary, indent=2))


if __name__ == "__main__":
    run_and_save_all_topics()
