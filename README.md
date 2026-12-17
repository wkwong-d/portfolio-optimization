# Portfolio Optimization for a College Endowment

A review of how a $100 million college endowment splits its money, using **mean-variance optimization** in Python. It asks two questions: is the current mix efficient, and what is the lowest-risk way to earn 0.8% a month?

This was a university project. I did the analysis and wrote all the code.

## The problem
The endowment kept the same mix from 2004 to 2020, rebalanced every month:

| Asset | Code in the data | Weight |
|---|---|---|
| Small-cap stocks | SMLSTK | 10% |
| Mid-cap stocks | MEDSTK | 15% |
| Large-cap stocks | LRGSTK | 30% |
| US bond index fund | VBMFX | 35% |
| Real estate (REITs) | REITs | 10% |

## Results

### 1. The current mix beat the market for the risk it took
| 2004–2020, monthly | Average return | Standard deviation | Annual Sharpe ratio |
|---|---|---|---|
| **Endowment** | 0.716% | 3.13% | **0.681** |
| S&P 500 (SPRET) | 0.866% | 4.15% | 0.639 |
| US stock market (VWRET) | 0.852% | 4.35% | 0.599 |

It earned less than the stock indexes, but with much less risk.

### 2. But it wasn't efficient
The same average return was possible with 2.28% monthly risk instead of 3.13%. Getting there needs large short positions, including −87% in small caps.

![Efficient frontier with the current and efficient portfolios](charts/efficient_frontier.png)

### 3. Reaching 0.8% a month
| Portfolio | Monthly risk | Main positions |
|---|---|---|
| Five assets + T-bills | 2.04% | 184% bonds, with 109% borrowed |
| Seven assets + T-bills | 1.65% | 480% large caps, short 289% VWRET and 244% SPRET |
| **No short sales, 40% cap per asset** | **3.52%** | 40% large caps, 27% mid caps, 22% bonds, 11% SPRET |

![Risk needed to reach the 0.8% monthly target](charts/target_return_risk.png)

**Only the last one is realistic.** The first two rely on heavy borrowing or short selling. With sensible limits, reaching 0.8% means taking more risk than the endowment does today (3.52% against 3.13%).

## Method
- **Frontier and tangency portfolio:** closed-form mean-variance solution with NumPy.
- **Risk-free rate:** the average T-bill return over the period, 0.101% a month.
- **Limits on weights:** no closed form, so solved numerically with SciPy's SLSQP.

## Limitations
- **In-sample results.** The weights are fitted to the same 17 years they are measured on, so future results would likely be worse.
- **The seven-asset gain is mostly a statistical artifact.** The two added indexes have a 0.99+ correlation with large caps, so the optimizer takes huge offsetting bets on tiny differences between them.
- No trading costs, short-selling costs or extra cost of borrowing.

## Files
| File | What it is |
|---|---|
| [`analysis.ipynb`](analysis.ipynb) | The full analysis with outputs and charts |
| [`analysis.py`](analysis.py) | The same code as a script |
| [`charts/`](charts/) | The charts above |

## How to run
The return data was provided by the course, so it isn't included. To run the code, put your own `Project.xlsx` in this folder:
- one sheet named `Monthly Return`
- dates in the first column, then `SMLSTK`, `MEDSTK`, `LRGSTK`, `VBMFX`, `REITs`, `VWRET`, `SPRET`, `TBILL`, in that order
- monthly returns as decimals (0.01 = 1%)

```
pip install -r requirements.txt
python analysis.py
```
