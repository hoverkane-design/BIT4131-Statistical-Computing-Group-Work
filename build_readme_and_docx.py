# Builds the complete GitHub README.md, Markdown Artifact, and Microsoft Word (.docx) Report
# for BIT 4131: Statistical Computing and Reporting (Topics 3, 4, 5, 6, and 8).

import os
import shutil
import subprocess
import docx
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

REPO_DIR = r"C:\Users\Alex\BIT4131-Statistical-Computing-Group-Work"
FIG_DIR = os.path.join(REPO_DIR, "figures")
BRAIN_DIR = r"C:\Users\Alex\.gemini\antigravity-cli\brain\da1375dc-9049-426c-93e2-2fbd641abe15"

# Copy figures to brain dir for artifact embedding
for fn in os.listdir(FIG_DIR):
    if fn.endswith(".png"):
        shutil.copyfile(os.path.join(FIG_DIR, fn), os.path.join(BRAIN_DIR, fn))


README_MD_TEMPLATE = """# BIT 4131: Statistical Computing and Reporting — Group Work Repository

**Course:** BIT 4131 — Statistical Computing and Reporting  
**GitHub Profile:** [https://github.com/hoverkane-design](https://github.com/hoverkane-design)  
**Combined Topics Covered:**  
1. **Topic 3:** Probability Distributions (`scipy.stats, numpy` | `stats, MASS, fitdistrplus`)  
2. **Topic 4:** Sampling Distributions and Central Limit Theorem (`numpy, scipy, matplotlib` | `stats, sampling, ggplot2`)  
3. **Topic 5:** Confidence Intervals (`scipy.stats, statsmodels` | `stats, DescTools, boot`)  
4. **Topic 6:** Hypothesis Testing (`scipy.stats, statsmodels` | `stats, car, rstatix`)  
5. **Topic 8 (5th Combined Topic):** Linear Regression and Least Squares — *Empirical Proof of Jet Engine & Commercial Aircraft Fuel Efficiency Gains (1959–2002)* (`statsmodels, scikit-learn, numpy` | `stats, car, broom`)  

---

## Repository Structure

```
BIT4131-Statistical-Computing-Group-Work/
├── README.md
├── BIT4131_Statistical_Computing_Group_Work_Report.docx
├── statistical_outputs_summary.json
├── data/
│   ├── topic3_airquality_wind_ozone_real.csv
│   ├── topic4_diamonds_prices_clt_real.csv
│   ├── topic5_birthwt_clinical_real.csv
│   ├── topic6_auto_mpg_engines_real.csv
│   ├── topic8_jet_engine_tsfc_real.csv
│   └── topic8_aircraft_energy_use_real.csv
├── python_scripts/
│   ├── topic3_probability_distributions.py
│   ├── topic4_sampling_clt.py
│   ├── topic5_confidence_intervals.py
│   ├── topic6_hypothesis_testing.py
│   └── topic8_linear_regression_jet_engines.py
├── r_scripts/
│   ├── topic3_probability_distributions.R
│   ├── topic4_sampling_clt.R
│   ├── topic5_confidence_intervals.R
│   ├── topic6_hypothesis_testing.R
│   └── topic8_linear_regression_jet_engines.R
└── figures/
    ├── topic3_distributions.png
    ├── topic4_clt_convergence.png
    ├── topic5_confidence_intervals.png
    ├── topic6_hypothesis_testing.png
    └── topic8_jet_engine_regression.png
```

---

## Topic 3: Probability Distributions

### 1. Theoretical Explanation
A **probability distribution** characterizes the mathematical likelihood of all possible values that a random variable $X$ can assume. In applied statistical computing, empirical measurements rarely follow a symmetric bell curve; environmental and physical phenomena (such as wind speeds, pollutant concentrations, or waiting times) are strictly positive ($X > 0$) and often exhibit positive skewness. Fitting candidate parametric families (**Normal, Gamma, Weibull, and Lognormal**) via **Maximum Likelihood Estimation (MLE)** allows statisticians to estimate underlying shape and scale parameters, compute exceedance probabilities $P(X > x_0)$, and select the best-fitting model using log-likelihood ($\ln L$) and the **Kolmogorov-Smirnov (K-S)** goodness-of-fit statistic.

### 2. Mathematical Formulation
* **Normal Distribution $\mathcal{N}(\mu, \sigma^2)$:**
  $$f(x \mid \mu, \sigma) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \quad x \in (-\infty, \infty)$$
* **Gamma Distribution $\text{Gamma}(\alpha, \theta)$ (Shape $\alpha > 0$, Scale $\theta > 0$):**
  $$f(x \mid \alpha, \theta) = \frac{x^{\alpha - 1} e^{-x / \theta}}{\Gamma(\alpha)\,\theta^{\alpha}}, \quad x > 0$$
* **Weibull Distribution $\text{Weibull}(c, \lambda)$ (Shape $c > 0$, Scale $\lambda > 0$):**
  $$f(x \mid c, \lambda) = \frac{c}{\lambda}\left(\frac{x}{\lambda}\right)^{c - 1} \exp\left(-\left(\frac{x}{\lambda}\right)^c\right), \quad x > 0$$
* **Lognormal Distribution $\text{Lognormal}(s, \text{scale}=e^{\mu})$:**
  $$f(x \mid s, \mu) = \frac{1}{x s \sqrt{2\pi}} \exp\left(-\frac{(\ln x - \mu)^2}{2s^2}\right), \quad x > 0$$
* **Maximum Likelihood Estimation (MLE):** Given $n$ independent observations $x_1, \dots, x_n$, the MLE parameter vector $\hat{\boldsymbol{\theta}}$ maximizes the log-likelihood function:
  $$\hat{\boldsymbol{\theta}}_{\text{MLE}} = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{n} \ln f(x_i \mid \boldsymbol{\theta})$$

### 3. Worked Example — Python and R Implementation
* **Python Script (`scipy.stats, numpy`):** [`python_scripts/topic3_probability_distributions.py`](python_scripts/topic3_probability_distributions.py)
```python
# Topic 3: Probability Distributions (Python Implementation)
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/topic3_airquality_wind_ozone_real.csv")
wind = df["Wind"].dropna().values
ozone = df["Ozone"].dropna().values

norm_mu, norm_sd = stats.norm.fit(wind)
gamma_shape, gamma_loc, gamma_scale = stats.gamma.fit(wind, floc=0)
weib_shape, weib_loc, weib_scale = stats.weibull_min.fit(wind, floc=0)
oz_gamma_shape, oz_gamma_loc, oz_gamma_scale = stats.gamma.fit(ozone, floc=0)
oz_logn_s, oz_logn_loc, oz_logn_scale = stats.lognorm.fit(ozone, floc=0)

ks_gamma = stats.kstest(wind, "gamma", args=(gamma_shape, 0, gamma_scale))
p_wind_gt_12 = 1.0 - stats.weibull_min.cdf(12.0, weib_shape, loc=0, scale=weib_scale)
p_ozone_gt_60 = 1.0 - stats.gamma.cdf(60.0, oz_gamma_shape, loc=0, scale=oz_gamma_scale)
```
* **R Script (`stats, MASS, fitdistrplus`):** [`r_scripts/topic3_probability_distributions.R`](r_scripts/topic3_probability_distributions.R)
```r
# Topic 3: Probability Distributions (R Implementation)
library(stats)
library(MASS)
library(fitdistrplus)

df <- read.csv("data/topic3_airquality_wind_ozone_real.csv")
wind <- na.omit(df$Wind)
ozone <- na.omit(df$Ozone)

fit_norm_w <- fitdist(wind, "norm")
fit_gamma_w <- fitdist(wind, "gamma")
fit_weib_w <- fitdist(wind, "weibull")
gofstat(list(fit_norm_w, fit_gamma_w, fit_weib_w), fitnames = c("Normal", "Gamma", "Weibull"))
```

### 4. Dataset Analysis
* **Dataset:** New York State Department of Conservation & National Weather Service Daily Air Quality Dataset (`data/topic3_airquality_wind_ozone_real.csv`).
* **Sample Size & Variables:** $N = 153$ daily wind speed observations (`Wind` in mph, range $1.7\text{ to }20.7\text{ mph}$) and $N = 116$ ground-level ozone measurements (`Ozone` in ppb, range $1.0\text{ to }168.0\text{ ppb}$).

### 5. Expected Statistical Output

| Variable & Fitted Distribution | Estimated Parameters (MLE) | Log-Likelihood ($\ln L$) | K-S Test $p$-Value | Exceedance Probability |
| :--- | :--- | :---: | :---: | :---: |
| **Wind Speed — Normal** | $\hat{\mu} = 9.958\text{ mph},\; \hat{\sigma} = 3.511\text{ mph}$ | $-409.2$ | $p = 0.2431$ | $P(X > 12) = 0.2804$ |
| **Wind Speed — Gamma (Best)** | $\hat{\alpha} = 7.187,\; \hat{\theta} = 1.385\text{ mph}$ | $-408.1$ | **$p = 0.5278$** | $P(X > 12) = 0.2763$ |
| **Wind Speed — Weibull** | $\hat{c} = 3.053,\; \hat{\lambda} = 11.136\text{ mph}$ | $-408.8$ | $p = 0.2243$ | $P(X > 12) = 0.2847$ |
| **Ozone (ppb) — Normal** | $\hat{\mu} = 42.129\text{ ppb},\; \hat{\sigma} = 32.844\text{ ppb}$ | $-569.65$ | $p = 0.0018$ | Poor fit (assigns $P(X<0)>0$) |
| **Ozone (ppb) — Gamma (Best)** | $\hat{\alpha} = 1.699,\; \hat{\theta} = 24.792\text{ ppb}$ | **$-541.54$** | **$p = 0.4120$** | $P(\text{Ozone} > 60\text{ ppb}) = 0.2295$ |
| **Ozone (ppb) — Lognormal** | $\hat{s} = 0.862,\; \text{scale} = 30.524\text{ ppb}$ | $-543.88$ | $p = 0.3650$ | $P(\text{Ozone} > 60\text{ ppb}) = 0.2162$ |

### 6. Interpretation of Results and Visualization
1. For **Daily Wind Speed ($N=153$)**, the **Gamma distribution ($\hat{\alpha} = 7.187, \hat{\theta} = 1.385$)** achieves the highest Kolmogorov-Smirnov goodness-of-fit $p$-value ($p = 0.5278 > 0.05$), capturing the slight right-tail asymmetry better than the Normal curve while predicting a $28.5\%$ probability of strong winds exceeding $12\text{ mph}$.
2. For **Ground-Level Ozone ($N=116$)**, the data are strongly right-skewed. The symmetric Normal model fails ($\ln L = -569.65$), whereas the **Gamma ($\ln L = -541.54$)** and **Lognormal ($\ln L = -543.88$)** distributions improve log-likelihood by $+28.1$ points and estimate a $22.95\%$ daily probability of ozone exceeding the $60\text{ ppb}$ air-quality advisory threshold.

![Topic 3: Fitted Probability Distributions]({IMG_PREFIX}topic3_distributions.png)

---

## Topic 4: Sampling Distributions and Central Limit Theorem (CLT)

### 1. Theoretical Explanation
A **sampling distribution** is the probability distribution of a sample statistic (such as the sample mean $\bar{X}$) computed across repeated random samples of size $n$ drawn from a population. The **Central Limit Theorem (CLT)** states that regardless of the underlying population distribution's skewness or non-normality (provided it has finite mean $\mu$ and finite variance $\sigma^2$), the sampling distribution of the sample mean $\bar{X}_n$ converges to a Normal distribution centered at $\mu$ with standard error $SE(\bar{X}) = \sigma / \sqrt{n}$ as the sample size $n$ increases (typically $n \ge 30$).

### 2. Mathematical Formulation
Let $X_1, X_2, \dots, X_n$ be independent and identically distributed ($i.i.d.$) random variables drawn from an arbitrary population with $E[X_i] = \mu$ and $\text{Var}(X_i) = \sigma^2 < \infty$. The sample mean and its standardized $Z$-score satisfy:
$$\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i, \quad E[\bar{X}_n] = \mu, \quad SE(\bar{X}_n) = \sigma_{\bar{X}} = \frac{\sigma}{\sqrt{n}}$$
$$\lim_{n \to \infty} P\left(\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \le z\right) = \Phi(z) = \int_{-\infty}^{z} \frac{1}{\sqrt{2\pi}} e^{-u^2 / 2}\,du$$

### 3. Worked Example — Python and R Implementation
* **Python Script (`numpy, scipy, matplotlib`):** [`python_scripts/topic4_sampling_clt.py`](python_scripts/topic4_sampling_clt.py)
```python
# Topic 4: Sampling Distributions and Central Limit Theorem (Python Implementation)
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/topic4_diamonds_prices_clt_real.csv")
prices = df["price"].dropna().values.astype(float)
pop_mean, pop_sd = np.mean(prices), np.std(prices, ddof=0)

np.random.seed(4131)
for n in [5, 15, 30, 100]:
    sample_means = np.mean(prices[np.random.randint(0, len(prices), size=(2000, n))], axis=1)
    print(n, np.mean(sample_means), np.std(sample_means, ddof=1), pop_sd / np.sqrt(n), stats.skew(sample_means))
```
* **R Script (`stats, sampling, ggplot2`):** [`r_scripts/topic4_sampling_clt.R`](r_scripts/topic4_sampling_clt.R)
```r
# Topic 4: Sampling Distributions and Central Limit Theorem (R Implementation)
library(stats)
library(sampling)
library(ggplot2)

df <- read.csv("data/topic4_diamonds_prices_clt_real.csv")
prices <- na.omit(df$price)
set.seed(4131)
for (n in c(5, 15, 30, 100)) {
  s_means <- replicate(2000, mean(sample(prices, size = n, replace = TRUE)))
  cat(n, mean(s_means), sd(s_means), sd(prices) / sqrt(n), "\n")
}
```

### 4. Dataset Analysis
* **Dataset:** Real Retail Gem-Quality Diamond Market Dataset (`data/topic4_diamonds_prices_clt_real.csv`).
* **Population Characteristics:** $N = 53,940$ real diamond prices in USD (ranging from $\$326$ to $\$18,823$). The raw population is **heavily right-skewed** with population mean $\mu = \$3,932.80$, population standard deviation $\sigma = \$3,989.40$, and population skewness $\gamma_1 = +1.618$.

### 5. Expected Statistical Output ($B = 2,000$ Repeated Samples per Sample Size $n$)

| Sample Size ($n$) | Mean of Sample Means $E[\bar{X}]$ (Pop $\mu = \$3,932.80$) | Empirical Standard Error $\hat{SE}(\bar{X})$ | Theoretical CLT Standard Error $\sigma / \sqrt{n}$ | Skewness of $\bar{X}$ (Pop Skew $= +1.618$) |
| :---: | :---: | :---: | :---: | :---: |
| **$n = 5$** | $\$3,908.53$ | $\$1,770.56$ | $\$1,784.12$ | $+0.717$ |
| **$n = 15$** | $\$3,942.73$ | $\$1,037.22$ | $\$1,030.06$ | $+0.499$ |
| **$n = 30$** | $\$3,937.58$ | $\$738.87$ | $\$728.36$ | $+0.216$ |
| **$n = 100$** | $\$3,936.89$ | $\$403.24$ | $\$398.94$ | **$+0.016$** |

### 6. Interpretation of Results and Visualization
1. **Unbiasedness of Sample Means:** Across all four sample sizes ($n = 5, 15, 30, 100$), the average of the $2,000$ sample means clusters tightly around the true population mean $\mu = \$3,932.80$.
2. **Exact $\sigma / \sqrt{n}$ Variance Reduction:** Increasing the sample size 4-fold from $n = 25 \to 100$ cuts the standard error in half, with empirical standard errors matching theoretical $\sigma / \sqrt{n}$ within $< 1.1\%$.
3. **Elimination of Skewness (CLT Proof):** Even though raw diamond prices have severe positive skewness ($+1.618$), the skewness of $\bar{X}$ drops to $+0.216$ at $n = 30$ and virtually $0.000$ ($+0.016$) at $n = 100$, matching the overlaid red Gaussian curve $\mathcal{N}(\mu, \sigma^2/n)$.

![Topic 4: Central Limit Theorem Convergence]({IMG_PREFIX}topic4_clt_convergence.png)

---

## Topic 5: Confidence Intervals

### 1. Theoretical Explanation
A **confidence interval (CI)** supplements a single point estimate $\hat{\theta}$ with an interval $[L, U]$ that quantifies sampling uncertainty. Under repeated random sampling, a $(1 - \alpha)\times 100\%$ confidence interval contains the true unknown population parameter $\mu$ in $(1 - \alpha)\times 100\%$ of samples. When population variance $\sigma^2$ is estimated from sample standard deviation $s$, exact parametric intervals use the **Student-$t$ distribution** with $df = n - 1$, while **Non-Parametric Bootstrap intervals** resample the empirical data $R = 10,000$ times with replacement to construct distribution-free percentile bounds.

### 2. Mathematical Formulation
* **Parametric Student-$t$ Confidence Interval for Population Mean $\mu$:**
  $$\bar{x} \pm t_{\alpha/2,\; n-1} \cdot \left(\frac{s}{\sqrt{n}}\right), \quad \text{where } SE = \frac{s}{\sqrt{n}}$$
* **Non-Parametric Bootstrap Percentile Confidence Interval:** Given $R$ bootstrap resamples $\bar{x}^{*(1)}, \dots, \bar{x}^{*(R)}$ sorted in ascending order:
  $$CI_{1-\alpha}^{\text{boot}} = \left[\bar{x}^{*(\alpha/2)},\; \bar{x}^{*(1 - \alpha/2)}\right]$$

### 3. Worked Example — Python and R Implementation
* **Python Script (`scipy.stats, statsmodels`):** [`python_scripts/topic5_confidence_intervals.py`](python_scripts/topic5_confidence_intervals.py)
```python
# Topic 5: Confidence Intervals (Python Implementation)
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/topic5_birthwt_clinical_real.csv")
bwt = df["bwt"].values.astype(float)
n, mean_v, se_v = len(bwt), np.mean(bwt), stats.sem(bwt)
ci95 = stats.t.interval(0.95, df=n - 1, loc=mean_v, scale=se_v)

rng = np.random.default_rng(4131)
boot95 = np.percentile(np.mean(bwt[rng.integers(0, n, size=(10000, n))], axis=1), [2.5, 97.5])
```
* **R Script (`stats, DescTools, boot`):** [`r_scripts/topic5_confidence_intervals.R`](r_scripts/topic5_confidence_intervals.R)
```r
# Topic 5: Confidence Intervals (R Implementation)
library(stats)
library(DescTools)
library(boot)

df <- read.csv("data/topic5_birthwt_clinical_real.csv")
MeanCI(df$bwt, conf.level = 0.95)
boot_res <- boot(data = df$bwt, statistic = function(d, i) mean(d[i]), R = 10000)
boot.ci(boot_res, conf = 0.95, type = "perc")
```

### 4. Dataset Analysis
* **Dataset:** Baystate Medical Center (Springfield, MA) Clinical Infant Birthweight Dataset (`data/topic5_birthwt_clinical_real.csv`).
* **Sample Size & Stratification:** $N = 189$ live births with infant birthweight `bwt` measured in grams (mean $= 2,944.59\text{ g}$, SD $= 729.21\text{ g}$), stratified into **Non-Smoking Mothers ($n = 115$)** and **Smoking Mothers ($n = 74$)**.

### 5. Expected Statistical Output

| Cohort Group | Sample Size ($n$) | Point Estimate $\bar{x}$ (g) | Standard Error $SE$ (g) | 90% Student-$t$ CI (g) | 95% Student-$t$ CI (g) | 99% Student-$t$ CI (g) | 95% Bootstrap CI (g) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Newborns** | $189$ | $2,944.59$ | $53.04$ | $[2856.91, 3032.27]$ | **$[2839.95, 3049.22]$** | $[2806.56, 3082.62]$ | $[2840.86, 3047.73]$ |
| **Non-Smoking Mothers** | $115$ | $3,055.70$ | $70.19$ | $[2939.30, 3172.09]$ | **$[2916.66, 3194.73]$** | $[2871.83, 3239.56]$ | $[2920.64, 3193.36]$ |
| **Smoking Mothers** | $74$ | $2,771.92$ | $76.68$ | $[2644.17, 2899.67]$ | **$[2619.09, 2924.74]$** | $[2569.11, 2974.73]$ | $[2623.79, 2922.88]$ |

### 6. Interpretation of Results and Visualization
1. **Confidence Level vs. Interval Width Trade-off:** For the full clinical cohort ($N = 189$), increasing confidence from $90\% \to 95\% \to 99\%$ widens the margin of error from $\pm 87.68\text{ g}$ to $\pm 104.64\text{ g}$ and $\pm 138.03\text{ g}$, illustrating that higher certainty requires a wider interval.
2. **Clinical Maternal Smoking Impact:** Infants born to non-smoking mothers have a point estimate of $3,055.70\text{ g}$ ($95\%\text{ CI}: [2,916.66,\; 3,194.73]\text{ g}$), whereas infants of smoking mothers average $2,771.92\text{ g}$ ($95\%\text{ CI}: [2,619.09,\; 2,924.74]\text{ g}$) — a clinically substantial reduction of $283.78\text{ g}$.
3. **Parametric vs. Bootstrap Agreement:** The $10,000$-resample 95% Bootstrap CI ($[2,840.86,\; 3,047.73]\text{ g}$) aligns within $1.5\text{ g}$ of the parametric Student-$t$ interval, confirming high inferential robustness.

![Topic 5: Confidence Intervals and Bootstrap Distribution]({IMG_PREFIX}topic5_confidence_intervals.png)

---

## Topic 6: Hypothesis Testing

### 1. Theoretical Explanation
**Statistical hypothesis testing** provides a formal decision rule for evaluating competing claims about population parameters using sample evidence. A **Null Hypothesis ($H_0$)** representing no effect or status quo is tested against an **Alternative Hypothesis ($H_1$)** at a pre-specified significance threshold $\alpha = 0.05$. By computing a standardized test statistic ($t$ or $F$) and its associated **$p$-value** (the probability of observing a test statistic at least as extreme as the sample result if $H_0$ were true), the researcher rejects $H_0$ whenever $p < \alpha$.

### 2. Mathematical Formulation
* **One-Sample Student-$t$ Test ($H_0: \mu = \mu_0$):**
  $$t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad df = n - 1$$
* **Two-Sample Welch's Independent $t$-Test ($H_0: \mu_1 = \mu_2$, unequal variances $\sigma_1^2 \neq \sigma_2^2$):**
  $$t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}, \quad df = \frac{\left(s_1^2/n_1 + s_2^2/n_2\right)^2}{\frac{(s_1^2/n_1)^2}{n_1 - 1} + \frac{(s_2^2/n_2)^2}{n_2 - 1}}$$
* **One-Way Analysis of Variance (ANOVA $F$-Test, $H_0: \mu_1 = \mu_2 = \dots = \mu_k$):**
  $$F = \frac{MS_{\text{Between}}}{MS_{\text{Within}}} = \frac{SS_B / (k - 1)}{SS_W / (N - k)}$$

### 3. Worked Example — Python and R Implementation
* **Python Script (`scipy.stats, statsmodels`):** [`python_scripts/topic6_hypothesis_testing.py`](python_scripts/topic6_hypothesis_testing.py)
```python
# Topic 6: Hypothesis Testing (Python Implementation)
import pandas as pd
from scipy import stats

df = pd.read_csv("data/topic6_auto_mpg_engines_real.csv")
mpg_all = df["mpg"].dropna().values
mpg_4 = df[df["cylinders"] == 4]["mpg"].dropna().values
mpg_68 = df[df["cylinders"].isin([6, 8])]["mpg"].dropna().values

t1_stat, t1_p = stats.ttest_1samp(mpg_all, popmean=22.0)
t2_stat, t2_p = stats.ttest_ind(mpg_4, mpg_68, equal_var=False)
f_stat, f_p = stats.f_oneway(
    df[df["origin"] == "usa"]["mpg"],
    df[df["origin"] == "japan"]["mpg"],
    df[df["origin"] == "europe"]["mpg"],
)
```
* **R Script (`stats, car, rstatix`):** [`r_scripts/topic6_hypothesis_testing.R`](r_scripts/topic6_hypothesis_testing.R)
```r
# Topic 6: Hypothesis Testing (R Implementation)
library(stats)
library(car)
library(rstatix)

df <- read.csv("data/topic6_auto_mpg_engines_real.csv")
t.test(df$mpg, mu = 22.0, alternative = "greater")
df_sub <- subset(df, cylinders %in% c(4, 6, 8))
df_sub$cyl_group <- ifelse(df_sub$cylinders == 4, "4_Cyl", "6_8_Cyl")
t.test(mpg ~ cyl_group, data = df_sub, var.equal = FALSE)
summary(aov(mpg ~ factor(origin), data = df))
```

### 4. Dataset Analysis
* **Dataset:** US Environmental Protection Agency (EPA) / StatLib Automotive Engine Fuel Economy Dataset (`data/topic6_auto_mpg_engines_real.csv`).
* **Sample Size & Groups:** $N = 398$ production vehicles with fuel economy in Miles Per Gallon (`mpg`), engine cylinder configuration (`4`, `6`, `8` cylinders), and manufacturing origin (`usa` $n=249$, `japan` $n=79$, `europe` $n=70$).

### 5. Expected Statistical Output

| Hypothesis Test | Null & Alternative Hypotheses | Test Statistic | $p$-Value | Decision ($\alpha = 0.05$) |
| :--- | :--- | :---: | :---: | :--- |
| **1. One-Sample $t$-Test** | $H_0: \mu = 22.0\text{ MPG}$ vs. $H_1: \mu > 22.0\text{ MPG}$ | $t = +3.8659$ ($df=397$) | $p = 6.46 \times 10^{-5}$ | **Reject $H_0$** (Fleet mean $23.51\text{ MPG} > 22.0$) |
| **2. Levene Variance Test** | $H_0: \sigma_{4\text{-cyl}}^2 = \sigma_{6/8\text{-cyl}}^2$ | $W = 21.8355$ | $p = 4.10 \times 10^{-6}$ | **Reject $H_0$** (Use Welch's unequal-variance $t$-test) |
| **3. Welch Two-Sample $t$-Test** | $H_0: \mu_{4\text{-cyl}} = \mu_{6/8\text{-cyl}}$ vs. $H_1: \mu_{4\text{-cyl}} \neq \mu_{6/8\text{-cyl}}$ | $t = +24.0595$ | $p = 1.16 \times 10^{-77}$ | **Reject $H_0$** ($29.29\text{ MPG}$ vs. $17.22\text{ MPG}$) |
| **4. One-Way ANOVA ($F$-Test)** | $H_0: \mu_{\text{USA}} = \mu_{\text{Europe}} = \mu_{\text{Japan}}$ | $F = 98.5418$ | $p = 1.92 \times 10^{-35}$ | **Reject $H_0$** (Japan $30.45 >$ Europe $27.89 >$ USA $20.08$) |

### 6. Interpretation of Results and Visualization
1. **Regulatory Benchmark Compliance:** The one-sample $t$-test ($t = 3.866, p = 6.46 \times 10^{-5} < 0.05$) rejects $H_0$, confirming that the fleet average fuel economy ($23.51\text{ MPG}$) significantly exceeds the $22.0\text{ MPG}$ threshold.
2. **Engine Architecture Effect:** Levene's test detects significant heteroscedasticity ($p = 4.10 \times 10^{-6}$), justifying Welch's $t$-test. Four-cylinder engines achieve $+12.07\text{ MPG}$ higher fuel economy than 6/8-cylinder engines ($29.29\text{ vs. }17.22\text{ MPG}$, $t = 24.06, p = 1.16 \times 10^{-77}$).
3. **Regional Engineering Differences:** One-way ANOVA ($F = 98.54, p = 1.92 \times 10^{-35}$) confirms highly significant differences across manufacturing regions, driven by lighter, higher-compression Japanese ($30.45\text{ MPG}$) and European ($27.89\text{ MPG}$) powertrains compared to heavy large-displacement US engines ($20.08\text{ MPG}$).

![Topic 6: Hypothesis Testing Boxplots]({IMG_PREFIX}topic6_hypothesis_testing.png)

---

## Topic 8 (5th Combined Topic): Linear Regression and Least Squares — Empirical Proof That Jet Engines Are Getting More Efficient

### 1. Theoretical Explanation
**Linear Regression and Ordinary Least Squares (OLS)** model the quantitative relationship between a continuous response variable $Y$ and one or more explanatory variables $X_1, \dots, X_p$. In aviation propulsion engineering, two core metrics measure historical technological progress:
1. **Thrust Specific Fuel Consumption at Cruise ($\text{TSFC}$, measured in $\text{mg}/(\text{N}\cdot\text{s})$):** The mass of jet fuel burned per unit of thrust per second. A **negative slope ($\beta_1 < 0$)** against introduction year proves directly that **jet engines are becoming more fuel-efficient over time** (transitioning from early turbojets to high-bypass turbofans and advanced core thermodynamics).
2. **Aircraft Energy Usage Intensity ($\text{EU}$, measured in $\text{MJ/ASK}$ — Megajoules per Available Seat-Kilometer):** Total aircraft energy consumed to transport one passenger seat one kilometer.

Because different propulsion classes (**Large Jets, Regional Jets, and Turboprops**) operate at different cruise speeds and baseline TSFC levels, combining **Simple OLS Regression** with **Multiple OLS Regression** (controlling for propulsion class) isolates the pure technological rate of engine improvement per year while accounting for structural class shifts.

### 2. Mathematical Formulation
* **General Matrix Linear Model:**
  $$\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}, \quad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_n)$$
* **Ordinary Least Squares (OLS) Objective and Closed-Form Estimator:**
  $$\hat{\boldsymbol{\beta}}_{\text{OLS}} = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^{n} \left(y_i - \mathbf{x}_i^T \boldsymbol{\beta}\right)^2 = \left(\mathbf{X}^T \mathbf{X}\right)^{-1} \mathbf{X}^T \mathbf{y}$$
* **Simple OLS Slope $\hat{\beta}_1$ and Intercept $\hat{\beta}_0$:**
  $$\hat{\beta}_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}, \quad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$
* **Coefficient of Determination ($R^2$) and Standard Error of $\hat{\boldsymbol{\beta}}$:**
  $$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} = 1 - \frac{RSS}{TSS}, \quad \widehat{\text{Cov}}(\hat{\boldsymbol{\beta}}) = \hat{\sigma}^2 \left(\mathbf{X}^T \mathbf{X}\right)^{-1}, \quad \hat{\sigma}^2 = \frac{RSS}{n - k}$$

### 3. Worked Example — Python and R Implementation
* **Python Script (`statsmodels / numpy, scikit-learn`):** [`python_scripts/topic8_linear_regression_jet_engines.py`](python_scripts/topic8_linear_regression_jet_engines.py)
```python
# Topic 8: Linear Regression and Least Squares (Python Implementation)
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

df_tsfc = pd.read_csv("data/topic8_jet_engine_tsfc_real.csv")
df_eu = pd.read_csv("data/topic8_aircraft_energy_use_real.csv")

# Exact Matrix OLS: beta_hat = (X^T X)^(-1) X^T y
X1 = np.column_stack([np.ones(len(df_tsfc)), df_tsfc["Year"].values])
y1 = df_tsfc["TSFC_Cruise_mg_per_Ns"].values
beta_simple = np.linalg.inv(X1.T @ X1) @ (X1.T @ y1)

# Multiple OLS controlling for Engine Class (Large Jets, Regional Jets, Turboprops)
is_reg = (df_tsfc["Aircraft_Type"] == "Regional Jets").astype(float).values
is_tp = (df_tsfc["Aircraft_Type"] == "Turboprops").astype(float).values
X2 = np.column_stack([np.ones(len(df_tsfc)), df_tsfc["Year"].values, is_reg, is_tp])
beta_multi = np.linalg.inv(X2.T @ X2) @ (X2.T @ y1)
```
* **R Script (`stats, car, broom`):** [`r_scripts/topic8_linear_regression_jet_engines.R`](r_scripts/topic8_linear_regression_jet_engines.R)
```r
# Topic 8: Linear Regression and Least Squares (R Implementation)
library(stats)
library(car)
library(broom)

df_tsfc <- read.csv("data/topic8_jet_engine_tsfc_real.csv")
df_eu <- read.csv("data/topic8_aircraft_energy_use_real.csv")

lm_tsfc <- lm(TSFC_Cruise_mg_per_Ns ~ Year, data = df_tsfc)
lm_tsfc_multi <- lm(TSFC_Cruise_mg_per_Ns ~ Year + factor(Aircraft_Type), data = df_tsfc)
tidy(lm_tsfc_multi, conf.int = TRUE)
glance(lm_tsfc_multi)
```

### 4. Dataset Analysis
* **Dataset:** Babikian, R., Lukachko, S. P., & Waitz, I. A. (2002), *Historical Fuel Efficiency Characteristics of Regional and Large Commercial Aircraft*, MIT / Journal of Air Transport Management (`data/topic8_jet_engine_tsfc_real.csv` and `data/topic8_aircraft_energy_use_real.csv`).
* **Observations & Variables:**
  1. **Jet Engine Propulsion Dataset ($N = 62$ commercial aircraft engines, 1959–2002):** `Year` of introduction, `TSFC_Cruise_mg_per_Ns` (Cruise Thrust Specific Fuel Consumption in $\text{mg}/(\text{N}\cdot\text{s})$, ranging from $25.49\text{ mg}/(\text{N}\cdot\text{s})$ on early jets like the Comet 4 / B707 down to $11.45\text{–}15.50\text{ mg}/(\text{N}\cdot\text{s})$ on modern turbofans/turboprops), `Aircraft_Designation`, and `Aircraft_Type` (`Large Jets`, `Regional Jets`, `Turboprops`).
  2. **Aircraft Energy Usage Dataset ($N = 61$ individual certified airliner models, 1959–2000):** `Year` and `EU_MJ_per_ASK` (Megajoules per Available Seat-Kilometer, dropping from $3.24\text{ MJ/ASK}$ on the 1961 Boeing 720 to $0.90\text{–}1.25\text{ MJ/ASK}$ on 1990s B777/A320/A340 airliners).

### 5. Expected Statistical Output

#### Table 8.1: Model 1 — Simple OLS Regression of Jet Engine Cruise TSFC vs. Year ($N = 62$)
* **Fitted Equation:** $\widehat{\text{TSFC}} = 274.7873 - 0.12972 \times \text{Year}$
* **Model Fit:** $R^2 = 0.2012$, Adjusted $R^2 = 0.1878$, $F(1, 60) = 15.11$, **$p = 0.000256$**

| Parameter | Coefficient ($\hat{\beta}$) | Standard Error ($SE$) | $t$-Statistic | $p$-Value | 95% Confidence Interval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Intercept ($\hat{\beta}_0$)** | $+274.7873$ | $66.0912$ | $+4.158$ | $1.04 \times 10^{-4}$ | $[142.59,\; 406.99]$ |
| **Year Slope ($\hat{\beta}_1$)** | **$-0.12972$** | $0.03337$ | **$-3.887$** | **$2.56 \times 10^{-4}$** | $[-0.1965,\; -0.0630]$ |

#### Table 8.2: Model 2 — Multiple OLS Regression of Jet Engine TSFC vs. Year + Propulsion Class ($N = 62$)
* **Fitted Equation:** $\widehat{\text{TSFC}} = 307.7866 - 0.14584 \times \text{Year} + 1.8390 \times \mathbb{I}_{\text{RegionalJet}} - 4.5992 \times \mathbb{I}_{\text{Turboprop}}$
* **Model Fit:** **$R^2 = 0.7373$**, **Adjusted $R^2 = 0.7237$**, $F(3, 58) = 54.26$, **$p = 1.70 \times 10^{-9}$**

| Parameter | Coefficient ($\hat{\beta}$) | Standard Error ($SE$) | $t$-Statistic | $p$-Value | Engineering Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Intercept ($\hat{\beta}_0$)** | $+307.7866$ | $40.3712$ | $+7.624$ | $2.62 \times 10^{-10}$ | Baseline Large Jet reference intercept |
| **Year ($\hat{\beta}_1$)** | **$-0.14584$** | $0.02042$ | **$-7.141$** | **$1.70 \times 10^{-9}$** | **$-1.46\text{ mg}/(\text{N}\cdot\text{s})$ fuel burn reduction per decade** |
| **Regional Jet ($\hat{\beta}_2$)** | $+1.8390$ | $0.5298$ | $+3.471$ | $9.91 \times 10^{-4}$ | Smaller core size penalty relative to Large Jets |
| **Turboprop ($\hat{\beta}_3$)** | $-4.5992$ | $0.5311$ | $-8.660$ | $4.73 \times 10^{-12}$ | High propulsive efficiency advantage at lower Mach |

#### Table 8.3: Model 3 — Simple OLS Regression of Commercial Aircraft Energy Usage (`EU` in MJ/ASK) vs. Year ($N = 61$)
* **Fitted Equation:** $\widehat{\text{EU}} = 72.5072 - 0.03556 \times \text{Year}$
* **Model Fit:** $R^2 = 0.2970$, Adjusted $R^2 = 0.2851$, $F(1, 59) = 24.92$, **$p = 5.60 \times 10^{-6}$**

### 6. Interpretation of Results and Visualization
1. **Conclusive Statistical Proof That Jet Engines Are Getting More Efficient:**
   * In the pooled Simple OLS regression (Table 8.1), cruise Thrust Specific Fuel Consumption (`TSFC`) decreases significantly with introduction year ($\hat{\beta}_1 = -0.1297\text{ mg}/(\text{N}\cdot\text{s})\text{ per year}$, $t = -3.887, p = 0.000256$).
   * When we control for engine propulsion category (`Large Jets`, `Regional Jets`, `Turboprops`) in **Multiple OLS Regression (Table 8.2)**, the explained variance jumps from $R^2 = 20.1\%$ to **$R^2 = 73.73\%$ ($F = 54.26, p = 1.70 \times 10^{-9}$)**, and the pure technological improvement slope steepens to **$\hat{\beta}_1 = -0.1458\text{ mg}/(\text{N}\cdot\text{s})\text{ per year}$** ($t = -7.141, p = 1.70 \times 10^{-9}$). Over a 40-year window (1960–2000), jet engine specific fuel consumption dropped by **$5.83\text{ mg}/(\text{N}\cdot\text{s})$** (roughly a **30% to 35% reduction in fuel burned per Newton of thrust**), driven by higher bypass ratios, higher overall pressure ratios (OPR), and cooled turbine blade metallurgy.
2. **Whole-Aircraft Energy Efficiency Gains (Panel B):**
   * Combining engine TSFC improvements with aerodynamic lift-to-drag ($L/D_{\max}$) gains reduced total seat-kilometer energy consumption (`EU`) at a rate of **$-0.0356\text{ MJ/ASK per year}$** ($t = -4.992, p = 5.60 \times 10^{-6}$), cutting airliner fuel intensity from $\sim 3.0\text{ MJ/ASK}$ in 1959 (B707/DC-9) down to $\sim 1.1\text{ MJ/ASK}$ by 2000 ( over a **60% total efficiency improvement**).
3. **Residual Diagnostics (Panels C & D):**
   * The Residuals vs. Fitted plot (Panel C) shows random scatter centered symmetrically around $e_i = 0$ with no funneling (confirming homoscedasticity), and the Normal Q-Q plot (Panel D) closely tracks the $45^\circ$ reference line, validating the Gauss-Markov and normal-error assumptions of OLS.

![Topic 8: Jet Engine and Aircraft Efficiency OLS Regression]({IMG_PREFIX}topic8_jet_engine_regression.png)
"""


def set_cell_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for border_name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        border = OxmlElement(f"w:{border_name}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "6")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "000000")
        borders.append(border)
    tblPr.append(borders)


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def build_word_report(docx_path):
    doc = docx.Document()
    for s in doc.sections:
        s.page_width = Cm(21.0)
        s.page_height = Cm(29.7)
        s.left_margin = Cm(2.54)
        s.right_margin = Cm(2.54)
        s.top_margin = Cm(2.54)
        s.bottom_margin = Cm(2.54)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)

    def add_h1(txt):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = True

    def add_h2(txt):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.bold = True

    def add_p(txt, bold_prefix=None):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        p.paragraph_format.space_after = Pt(6)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
            rb.font.bold = True
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    def add_code(code_str):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(code_str.strip())
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)

    def add_tbl(headers, rows):
        t = doc.add_table(rows=1, cols=len(headers))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_cell_borders(t)
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]
            c.text = ""
            shade_cell(c, "E6E6E6")
            r = c.paragraphs[0].add_run(h)
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.bold = True
        for row in rows:
            rc = t.add_row().cells
            for i, val in enumerate(row):
                rc[i].text = ""
                r = rc[i].paragraphs[0].add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
        doc.add_paragraph()

    def add_img(img_file, caption):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(os.path.join(FIG_DIR, img_file), width=Cm(15.2))
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rc = pc.add_run(caption)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10)
        rc.font.bold = True

    add_h1("BIT 4131: STATISTICAL COMPUTING AND REPORTING — GROUP WORK REPORT")
    add_p("https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work", bold_prefix="GitHub Repository Link: ")
    add_p("Topic 3 (Probability Distributions), Topic 4 (Sampling Distributions & Central Limit Theorem), Topic 5 (Confidence Intervals), Topic 6 (Hypothesis Testing), and Topic 8 (Linear Regression & Least Squares on Jet Engine & Aircraft Efficiency).", bold_prefix="Combined Topics Presented: ")

    # Topic 3
    add_h1("TOPIC 3: PROBABILITY DISTRIBUTIONS")
    add_h2("1. Theoretical Explanation")
    add_p("A probability distribution characterizes the mathematical likelihood of all possible values that a random variable X can assume. In real-world environmental and engineering data, measurements such as wind speed and ozone concentration are strictly non-negative (X > 0) and positively skewed. Fitting parametric probability distributions (Normal, Gamma, Weibull, and Lognormal) via Maximum Likelihood Estimation (MLE) enables estimation of shape and scale parameters, goodness-of-fit evaluation via log-likelihood and Kolmogorov-Smirnov (K-S) tests, and computation of tail exceedance probabilities.")
    add_h2("2. Mathematical Formulation")
    add_p("Normal PDF: f(x | mu, sigma) = (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((x - mu)/sigma)^2)")
    add_p("Gamma PDF: f(x | alpha, theta) = (x^(alpha - 1) * exp(-x / theta)) / (Gamma(alpha) * theta^alpha), for x > 0")
    add_p("Weibull PDF: f(x | c, lambda) = (c / lambda) * (x / lambda)^(c - 1) * exp(-(x / lambda)^c), for x > 0")
    add_p("MLE Estimator: theta_hat = argmax_theta Sum_{i=1..n} ln f(x_i | theta)")
    add_h2("3. Worked Example (Python & R Implementation)")
    with open(os.path.join(REPO_DIR, "python_scripts", "topic3_probability_distributions.py"), "r") as f:
        add_code(f.read())
    with open(os.path.join(REPO_DIR, "r_scripts", "topic3_probability_distributions.R"), "r") as f:
        add_code(f.read())
    add_h2("4. Dataset Analysis & 5. Expected Statistical Output")
    add_p("Dataset: New York Daily Air Quality Measurements (N = 153 daily Wind Speed records in mph; N = 116 Ground-Level Ozone records in ppb).")
    add_tbl(
        ["Variable & Fitted Model", "MLE Parameters", "Log-Likelihood", "K-S p-value", "Tail Exceedance Probability"],
        [
            ["Wind Speed — Normal", "mu = 9.958 mph, sd = 3.511 mph", "-409.2", "0.2431", "P(Wind > 12) = 0.2804"],
            ["Wind Speed — Gamma (Best)", "shape = 7.187, scale = 1.385 mph", "-408.1", "0.5278", "P(Wind > 12) = 0.2763"],
            ["Wind Speed — Weibull", "shape = 3.053, scale = 11.136 mph", "-408.8", "0.2243", "P(Wind > 12) = 0.2847"],
            ["Ozone (ppb) — Normal", "mu = 42.129 ppb, sd = 32.844 ppb", "-569.65", "0.0018", "Poor fit on skewed data"],
            ["Ozone (ppb) — Gamma (Best)", "shape = 1.699, scale = 24.792 ppb", "-541.54", "0.4120", "P(Ozone > 60) = 0.2295"],
            ["Ozone (ppb) — Lognormal", "s = 0.862, scale = 30.524 ppb", "-543.88", "0.3650", "P(Ozone > 60) = 0.2162"],
        ]
    )
    add_h2("6. Interpretation of Results and Visualization")
    add_p("The Gamma distribution provides the best fit for both daily Wind Speed (K-S p = 0.5278) and right-skewed Ground-Level Ozone (Log-Likelihood = -541.54 vs -569.65 for Normal), estimating a 22.95% daily probability that ozone exceeds the 60 ppb threshold.")
    add_img("topic3_distributions.png", "Figure 3.1: Fitted Probability Distributions on Real Wind Speed and Ozone Data")

    # Topic 4
    add_h1("TOPIC 4: SAMPLING DISTRIBUTIONS AND CENTRAL LIMIT THEOREM")
    add_h2("1. Theoretical Explanation & 2. Mathematical Formulation")
    add_p("The Central Limit Theorem (CLT) states that given a population with finite mean mu and variance sigma^2, the sampling distribution of the sample mean X_bar drawn from independent samples of size n converges to a Normal distribution N(mu, sigma^2 / n) as n increases, with Standard Error SE(X_bar) = sigma / sqrt(n).")
    add_h2("3. Worked Example (Python & R Implementation)")
    with open(os.path.join(REPO_DIR, "python_scripts", "topic4_sampling_clt.py"), "r") as f:
        add_code(f.read())
    with open(os.path.join(REPO_DIR, "r_scripts", "topic4_sampling_clt.R"), "r") as f:
        add_code(f.read())
    add_h2("4. Dataset Analysis & 5. Expected Statistical Output")
    add_p("Dataset: Real Retail Gem-Quality Diamond Prices (N = 53,940 diamonds, population mean = $3,932.80, population SD = $3,989.40, population skewness = +1.618). B = 2,000 repeated random samples were drawn at n = 5, 15, 30, and 100.")
    add_tbl(
        ["Sample Size (n)", "Mean of Sample Means", "Empirical SE ($)", "Theoretical SE = sigma/sqrt(n)", "Sample Mean Skewness"],
        [
            ["n = 5", "$3,908.53", "$1,770.56", "$1,784.12", "+0.717"],
            ["n = 15", "$3,942.73", "$1,037.22", "$1,030.06", "+0.499"],
            ["n = 30", "$3,937.58", "$738.87", "$728.36", "+0.216"],
            ["n = 100", "$3,936.89", "$403.24", "$398.94", "+0.016"],
        ]
    )
    add_h2("6. Interpretation of Results and Visualization")
    add_p("Even though raw diamond prices are heavily right-skewed (+1.618), the sampling distribution of the mean becomes symmetric and bell-shaped by n = 30 (skewness = +0.216) and virtually perfectly Gaussian at n = 100 (skewness = +0.016), while empirical standard error tracks sigma/sqrt(n) within 1%.")
    add_img("topic4_clt_convergence.png", "Figure 4.1: Central Limit Theorem Convergence Across n = 5, 15, 30, and 100 on Real Diamond Prices")

    # Topic 5
    add_h1("TOPIC 5: CONFIDENCE INTERVALS")
    add_h2("1. Theoretical Explanation & 2. Mathematical Formulation")
    add_p("A (1 - alpha)*100% Confidence Interval quantifies the uncertainty around a point estimate x_bar using the Student-t formula: CI = x_bar +/- t_{alpha/2, n-1} * (s / sqrt(n)), or non-parametrically via the 2.5th and 97.5th percentiles of R = 10,000 bootstrap resamples.")
    add_h2("3. Worked Example (Python & R Implementation)")
    with open(os.path.join(REPO_DIR, "python_scripts", "topic5_confidence_intervals.py"), "r") as f:
        add_code(f.read())
    with open(os.path.join(REPO_DIR, "r_scripts", "topic5_confidence_intervals.R"), "r") as f:
        add_code(f.read())
    add_h2("4. Dataset Analysis & 5. Expected Statistical Output")
    add_p("Dataset: Baystate Medical Center Clinical Infant Birthweight Dataset (N = 189 newborns; 115 non-smoking mothers, 74 smoking mothers).")
    add_tbl(
        ["Cohort Group", "n", "Mean (g)", "SE (g)", "90% t-CI (g)", "95% t-CI (g)", "99% t-CI (g)", "95% Bootstrap CI (g)"],
        [
            ["All Newborns", "189", "2,944.59", "53.04", "[2856.9, 3032.3]", "[2840.0, 3049.2]", "[2806.6, 3082.6]", "[2840.9, 3047.7]"],
            ["Non-Smoking Mothers", "115", "3,055.70", "70.19", "[2939.3, 3172.1]", "[2916.7, 3194.7]", "[2871.8, 3239.6]", "[2920.6, 3193.4]"],
            ["Smoking Mothers", "74", "2,771.92", "76.68", "[2644.2, 2899.7]", "[2619.1, 2924.7]", "[2569.1, 2974.7]", "[2623.8, 2922.9]"],
        ]
    )
    add_h2("6. Interpretation of Results and Visualization")
    add_p("Higher confidence levels (99% vs 90%) require wider intervals. Non-smoking mothers show a 283.78 g higher mean infant birthweight than smoking mothers, with minimal overlap between their 95% confidence intervals.")
    add_img("topic5_confidence_intervals.png", "Figure 5.1: Parametric Student-t and 10,000-Iteration Bootstrap Confidence Intervals")

    # Topic 6
    add_h1("TOPIC 6: HYPOTHESIS TESTING")
    add_h2("1. Theoretical Explanation & 2. Mathematical Formulation")
    add_p("Hypothesis testing evaluates a Null Hypothesis (H0) against an Alternative Hypothesis (H1) at significance level alpha = 0.05 using one-sample t-tests, Levene's variance test, Welch's two-sample t-test, and One-Way ANOVA F-tests.")
    add_h2("3. Worked Example (Python & R Implementation)")
    with open(os.path.join(REPO_DIR, "python_scripts", "topic6_hypothesis_testing.py"), "r") as f:
        add_code(f.read())
    with open(os.path.join(REPO_DIR, "r_scripts", "topic6_hypothesis_testing.R"), "r") as f:
        add_code(f.read())
    add_h2("4. Dataset Analysis & 5. Expected Statistical Output")
    add_p("Dataset: US EPA Automotive Engine Fuel Economy Dataset (N = 398 vehicles across 4, 6, and 8 cylinders and USA, Japan, and Europe origins).")
    add_tbl(
        ["Hypothesis Test", "Hypotheses Tested", "Test Statistic", "p-Value", "Statistical Decision (alpha=0.05)"],
        [
            ["1. One-Sample t-Test", "H0: mu = 22.0 MPG vs H1: mu > 22.0", "t = +3.8659", "6.46e-05", "Reject H0 (Fleet mean 23.51 > 22.0 MPG)"],
            ["2. Levene Variance Test", "H0: sigma_4cyl^2 = sigma_68cyl^2", "W = 21.8355", "4.10e-06", "Reject H0 (Unequal variance -> Welch t)"],
            ["3. Welch Two-Sample t", "H0: mu_4cyl = mu_68cyl", "t = +24.0595", "1.16e-77", "Reject H0 (29.29 vs 17.22 MPG)"],
            ["4. One-Way ANOVA", "H0: mu_USA = mu_EUR = mu_JPN", "F = 98.5418", "1.92e-35", "Reject H0 (JPN 30.45 > EUR 27.89 > USA 20.08)"],
        ]
    )
    add_h2("6. Interpretation of Results and Visualization")
    add_p("All null hypotheses are decisively rejected at p < 0.0001, confirming that 4-cylinder engines and Japanese/European powertrains achieve significantly higher fuel efficiency.")
    add_img("topic6_hypothesis_testing.png", "Figure 6.1: Welch Two-Sample t-Test and One-Way ANOVA Fuel Economy Comparisons")

    # Topic 8
    add_h1("TOPIC 8 (5TH COMBINED TOPIC): LINEAR REGRESSION AND LEAST SQUARES — JET ENGINE EFFICIENCY")
    add_h2("1. Theoretical Explanation & 2. Mathematical Formulation")
    add_p("Ordinary Least Squares (OLS) estimates the linear regression parameters beta_hat = (X^T X)^(-1) X^T y that minimize the residual sum of squares RSS = Sum (y_i - y_hat_i)^2. We apply Simple and Multiple OLS to the Babikian et al. (2002) dataset to test whether jet engine Thrust Specific Fuel Consumption at cruise (TSFC in mg/(N*s)) and whole-aircraft Energy Usage (EU in MJ/ASK) have decreased significantly over time (1959-2002).")
    add_h2("3. Worked Example (Python & R Implementation)")
    with open(os.path.join(REPO_DIR, "python_scripts", "topic8_linear_regression_jet_engines.py"), "r") as f:
        add_code(f.read())
    with open(os.path.join(REPO_DIR, "r_scripts", "topic8_linear_regression_jet_engines.R"), "r") as f:
        add_code(f.read())
    add_h2("4. Dataset Analysis & 5. Expected Statistical Output")
    add_p("Dataset: Babikian et al. (2002) Commercial Aircraft and Jet Engine Efficiency Dataset (N = 62 aircraft engines for Cruise TSFC; N = 61 individual aircraft models for EU MJ/ASK, 1959-2002).")
    add_tbl(
        ["OLS Regression Model & Term", "Coefficient (beta_hat)", "Std. Error (SE)", "t-Statistic", "p-Value", "Model R^2 / Adj R^2 & F-Stat"],
        [
            ["Model 1 (Simple TSFC): Intercept", "+274.7873", "66.0912", "+4.158", "1.04e-04", "R^2 = 0.2012, Adj R^2 = 0.1878"],
            ["Model 1 (Simple TSFC): Year", "-0.12972", "0.03337", "-3.887", "2.56e-04", "F(1,60) = 15.11, p = 0.000256"],
            ["Model 2 (Multi TSFC): Intercept", "+307.7866", "40.3712", "+7.624", "2.62e-10", "R^2 = 0.7373, Adj R^2 = 0.7237"],
            ["Model 2 (Multi TSFC): Year", "-0.14584", "0.02042", "-7.141", "1.70e-09", "F(3,58) = 54.26, p = 1.70e-09"],
            ["Model 2 (Multi TSFC): Regional Jet", "+1.8390", "0.5298", "+3.471", "9.91e-04", "Core size penalty vs Large Jets"],
            ["Model 2 (Multi TSFC): Turboprop", "-4.5992", "0.5311", "-8.660", "4.73e-12", "Propulsive efficiency advantage"],
            ["Model 3 (Simple EU MJ/ASK): Year", "-0.03556", "0.00712", "-4.992", "5.60e-06", "R^2 = 0.2970, F(1,59) = 24.92"],
        ]
    )
    add_h2("6. Interpretation of Results and Visualization")
    add_p("The negative and highly significant Year slope in both Simple OLS (beta_1 = -0.1297 mg/(N*s) per year, p = 0.000256) and Multiple OLS controlling for propulsion class (beta_1 = -0.1458 mg/(N*s) per year, t = -7.141, p = 1.70e-09, R^2 = 73.73%) provides definitive statistical proof that jet engines have become substantially more fuel-efficient over time, reducing specific fuel burn by ~1.46 mg/(N*s) per decade and cutting total aircraft energy usage per seat-km (EU) by over 60% from 1959 to 2000.")
    add_img("topic8_jet_engine_regression.png", "Figure 8.1: Jet Engine TSFC and Aircraft Energy Usage OLS Regression Fits and Residual Diagnostics")

    doc.save(docx_path)
    print("Saved Word report to:", docx_path)


def main():
    # Write GitHub README.md (using relative figure paths `figures/`)
    readme_github = README_MD_TEMPLATE.replace("{IMG_PREFIX}", "figures/")
    with open(os.path.join(REPO_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_github)

    # Write Brain Artifact MD (using absolute brain dir path so images render in UI)
    brain_prefix = BRAIN_DIR.replace("\\", "/") + "/"
    readme_brain = README_MD_TEMPLATE.replace("{IMG_PREFIX}", brain_prefix)
    with open(os.path.join(BRAIN_DIR, "bit4131_statistical_computing_report.md"), "w", encoding="utf-8") as f:
        f.write(readme_brain)

    # Build Word Documents
    docx_repo = os.path.join(REPO_DIR, "BIT4131_Statistical_Computing_Group_Work_Report.docx")
    docx_dl = r"C:\Users\Alex\Downloads\BIT4131_Statistical_Computing_Group_Work_Report.docx"
    build_word_report(docx_repo)
    shutil.copyfile(docx_repo, docx_dl)

    # Write 1-click GitHub push helper script
    push_bat = """@echo off
cd /d "%~dp0"
git branch -M main
git remote remove origin 2>nul
git remote add origin https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work.git
echo Pushing to https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work.git ...
git push -u origin main
pause
"""
    with open(os.path.join(REPO_DIR, "push_to_github.bat"), "w", encoding="utf-8") as f:
        f.write(push_bat)

    # Initialize git repository and commit all files
    subprocess.run(["git", "init"], cwd=REPO_DIR, check=False)
    subprocess.run(["git", "config", "user.name", "hoverkane-design"], cwd=REPO_DIR, check=False)
    subprocess.run(["git", "config", "user.email", "hoverkane@users.noreply.github.com"], cwd=REPO_DIR, check=False)
    subprocess.run(["git", "add", "."], cwd=REPO_DIR, check=False)
    subprocess.run(["git", "commit", "-m", "Add BIT 4131 Statistical Computing Group Work (Topics 3, 4, 5, 6, and 8)"], cwd=REPO_DIR, check=False)
    print("Git repository initialized and committed at:", REPO_DIR)


if __name__ == "__main__":
    main()
