# %% [markdown]
# # Portfolio optimization for a college endowment
# Reviews a $100M endowment's fixed asset mix over 2004-2020, then finds
# lower-risk portfolios with mean-variance optimization.
#
# Returns are monthly. Needs `Project.xlsx` (not included, see the README).

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "legend.frameon": False})


def print_weights(names, weights, rf_weight = None):
    for name, weight in zip(names, weights):
        print(f"  {name}: {weight:.4f}")
    if rf_weight is not None:
        print(f"  Risk-free asset: {round(rf_weight, 4) + 0:.4f}")


# %% [markdown]
# ## 1. Past performance
# The fund is rebalanced to its target weights at the end of every month.
# The portfolio and both benchmarks use the same 204 months.

# %%
df = pd.read_excel("Project.xlsx", sheet_name = "Monthly Return", index_col = 0)

weights = [0.1, 0.15, 0.3, 0.35, 0.1]
portfolio_starting_value = pow(10, 8)
portfolio_df = pd.DataFrame(index = df.index, columns = list(df.columns[:5]) + ["Portfolio Value"], dtype = float)

for i in range(portfolio_df.shape[0]):
    for j in range(5):
        if i == 0:
            portfolio_df.iloc[i, j] = portfolio_starting_value * weights[j] * (1 + df.iloc[i, j])
        else:
            portfolio_df.iloc[i, j] = portfolio_df.iloc[i-1, 5] * weights[j] * (1 + df.iloc[i, j])
    portfolio_df.iloc[i, 5] = portfolio_df.iloc[i, :5].sum()

portfolio_return = portfolio_df["Portfolio Value"].pct_change()
# pct_change has no value for the first month, so work it out from the starting value
portfolio_return.iloc[0] = portfolio_df["Portfolio Value"].iloc[0] / portfolio_starting_value - 1

rf = df["TBILL"].mean()
print(f"Monthly risk-free rate (average T-bill): {rf:.4%}")

for name, r in {"Portfolio": portfolio_return, "VWRET": df["VWRET"], "SPRET": df["SPRET"]}.items():
    sharpe = (r.mean() - rf) / r.std()
    print(f"{name}: {len(r)} months, mean {r.mean():.4%}, sd {r.std():.4%}, "
          f"annual Sharpe {sharpe * np.sqrt(12):.3f}")

# %% [markdown]
# ## 2. Efficient frontier with the five current assets
# Closed-form mean-variance solution. Short sales allowed, no risk-free asset.

# %%
assets = df.columns[:5]
R = np.array(df.iloc[:, :5].mean(axis = 0))
omega = np.array(df.iloc[:, :5].cov())
omega_inv = np.linalg.inv(omega)
ones = np.ones(len(R))

A = R @ omega_inv @ R
B = R @ omega_inv @ ones
C = ones @ omega_inv @ ones


def frontier_weights(mu):
    l = (mu * C - B) / (A * C - B * B)
    g = (A - B * mu) / (A * C - B * B)
    return l * omega_inv @ R + g * omega_inv @ ones


mu_list = np.linspace(-0.005, 0.015, 201)
frontier_std = [np.sqrt(frontier_weights(mu) @ omega @ frontier_weights(mu)) for mu in mu_list]

# %% [markdown]
# ## 3. Is the current mix efficient?
# Compare it with the lowest-risk portfolio that has the same expected return.

# %%
current_expected_return = np.array(weights) @ R
current_expected_std = np.sqrt(np.array(weights) @ omega @ np.array(weights))

efficient_portfolio_weights = frontier_weights(current_expected_return)
efficient_portfolio_std = np.sqrt(efficient_portfolio_weights @ omega @ efficient_portfolio_weights)

print(f"Expected return of both: {current_expected_return:.4%}")
print(f"Current portfolio:   sd {current_expected_std:.4%}, "
      f"monthly Sharpe {(current_expected_return - rf) / current_expected_std:.3f}")
print(f"Efficient portfolio: sd {efficient_portfolio_std:.4%}, "
      f"monthly Sharpe {(current_expected_return - rf) / efficient_portfolio_std:.3f}")
print("Efficient weights:")
print_weights(assets, efficient_portfolio_weights)

fig, ax = plt.subplots(figsize = (9, 5.5))
ax.plot(np.array(frontier_std) * 100, mu_list * 100, color = BLUE, lw = 2, label = "Frontier (five risky assets)")
ax.plot([efficient_portfolio_std * 100, current_expected_std * 100], [current_expected_return * 100] * 2,
        color = "#999999", lw = 1, ls = "--")
ax.scatter(current_expected_std * 100, current_expected_return * 100, s = 80, color = ORANGE, zorder = 3,
           label = "Current portfolio")
ax.scatter(efficient_portfolio_std * 100, current_expected_return * 100, s = 80, color = AQUA, zorder = 3,
           label = "Efficient portfolio, same return")
ax.annotate(f"Current: {current_expected_std:.2%}", (current_expected_std * 100, current_expected_return * 100),
            xytext = (10, -4), textcoords = "offset points")
ax.annotate(f"Efficient: {efficient_portfolio_std:.2%}", (efficient_portfolio_std * 100, current_expected_return * 100),
            xytext = (-10, 10), textcoords = "offset points", ha = "right")
ax.set(title = "Same return, less risk: the current mix is not efficient", xlim = (0, 5),
       xlabel = "Monthly standard deviation (%)", ylabel = "Monthly expected return (%)")
ax.legend(loc = "lower left")
fig.savefig("charts/efficient_frontier.png", dpi = 150, bbox_inches = "tight")
plt.show()

# %% [markdown]
# ## 4. Adding a risk-free asset: the tangency portfolio
# The fund can now lend or borrow at the average T-bill rate.

# %%
excess = R - rf
tangency_portfolio_weights = omega_inv @ excess / (ones @ omega_inv @ excess)
tangency_return = tangency_portfolio_weights @ R
tangency_std = np.sqrt(tangency_portfolio_weights @ omega @ tangency_portfolio_weights)

print(f"Tangency portfolio: return {tangency_return:.4%}, sd {tangency_std:.4%}, "
      f"monthly Sharpe {(tangency_return - rf) / tangency_std:.3f}")
print_weights(assets, tangency_portfolio_weights, 1 - tangency_portfolio_weights.sum())

# %% [markdown]
# ## 5. Efficient portfolios with the risk-free asset
# One matches the current expected return, the other reaches a 0.8% monthly target.
# A negative risk-free weight means borrowing.


# %%
def efficient_with_rf(mu, R, omega):
    """Lowest-risk risky weights for a target return; the rest goes in the risk-free asset."""
    excess = R - rf
    omega_inv = np.linalg.inv(omega)
    return (mu - rf) / (excess @ omega_inv @ excess) * omega_inv @ excess


target = 0.008
for label, mu in {"Current expected return": current_expected_return, "0.8% target": target}.items():
    w = efficient_with_rf(mu, R, omega)
    print(f"{label}: return {w @ R + (1 - w.sum()) * rf:.4%}, sd {np.sqrt(w @ omega @ w):.4%}")
    print_weights(assets, w, 1 - w.sum())

std_5 = np.sqrt(w @ omega @ w)

# %% [markdown]
# ## 6. Seven risky assets
# Adds the two index returns in the data set, VWRET and SPRET.
# Both move almost one-for-one with LRGSTK, so treat the result with care.

# %%
R7 = np.array(df.iloc[:, :7].mean(axis = 0))
omega7 = np.array(df.iloc[:, :7].cov())

w7 = efficient_with_rf(target, R7, omega7)
std_7 = np.sqrt(w7 @ omega7 @ w7)
print(f"0.8% target, seven assets: return {w7 @ R7 + (1 - w7.sum()) * rf:.4%}, sd {std_7:.4%}")
print_weights(df.columns[:7], w7, 1 - w7.sum())
print("Correlation with LRGSTK:")
print(df[["VWRET", "SPRET"]].corrwith(df["LRGSTK"]).round(3).to_string())

# %% [markdown]
# ## 7. Realistic limits: no short sales, at most 40% in any asset
# No closed form here, so this uses a numerical solver (SLSQP).
# T-bills are treated as a riskless asset: their variance and covariances are set to zero.

# %%
R_all = np.array(df.mean(axis = 0))
omega_all = np.array(df.cov())
omega_all[:, -1] = 0
omega_all[-1, :] = 0
n = len(R_all)


def portfolio_variance(x):
    # In %^2. The raw variance is about 0.001, small enough that the solver stops too early.
    return x @ omega_all @ x * 1e4


constraints = ({"type": "eq", "fun": lambda x: 1 - np.sum(x)},
               {"type": "eq", "fun": lambda x: (target - x @ R_all) * 100})
result = minimize(portfolio_variance, np.ones(n) / n, method = "SLSQP", bounds = [(0, 0.4)] * n,
                  constraints = constraints, options = {"ftol": 1e-10, "maxiter": 500})
if not result.success:
    raise RuntimeError(result.message)

limited_weights = result.x
limited_std = np.sqrt(limited_weights @ omega_all @ limited_weights)
print(f"0.8% target with limits: return {limited_weights @ R_all:.4%}, sd {limited_std:.4%}")
print_weights(df.columns, limited_weights)

# %% [markdown]
# ## 8. What the limits cost
# Return against risk for each case.

# %%
std_axis = np.linspace(0, 0.045, 50)
sharpe_5 = (target - rf) / std_5
sharpe_7 = (target - rf) / std_7

fig, ax = plt.subplots(figsize = (9, 5.5))
ax.plot(std_axis * 100, (rf + sharpe_7 * std_axis) * 100, color = ORANGE, lw = 2, label = "Seven risky assets + T-bills")
ax.plot(std_axis * 100, (rf + sharpe_5 * std_axis) * 100, color = BLUE, lw = 2, label = "Five risky assets + T-bills")
ax.axhline(target * 100, color = "#999999", lw = 1, ls = "--")
for std, color, text, offset, align in [
        (std_7, ORANGE, f"{std_7:.2%}", (-8, 8), "right"),
        (std_5, BLUE, f"{std_5:.2%}", (8, -18), "left"),
        (limited_std, AQUA, f"With limits: {limited_std:.2%}", (0, -22), "center")]:
    ax.scatter(std * 100, target * 100, s = 80, color = color, zorder = 3,
               label = "No short sales, 40% cap" if color == AQUA else None)
    ax.annotate(text, (std * 100, target * 100), xytext = offset, textcoords = "offset points", ha = align)
ax.set(title = "Risk needed to reach the 0.8% monthly target", xlim = (0, 4.5), ylim = (0, 2),
       xlabel = "Monthly standard deviation (%)", ylabel = "Monthly expected return (%)")
ax.legend(loc = "upper left")
fig.savefig("charts/target_return_risk.png", dpi = 150, bbox_inches = "tight")
plt.show()
