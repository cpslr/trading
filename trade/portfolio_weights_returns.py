# portfolio_weights_returns
# Exported from Fincept Notebook (cells marked with "# %%")

# %% [markdown]
# # 📘 Fincept Notebook — Portfolio Weights & Returns
#
# **Portfolio · Beginner · ~12 min · Standard library only**
#
# A portfolio's weights — each holding's share of total market value — drive its overall return and risk. After a year in which holdings move differently, those weights drift away from your targets, so you rebalance: sell what grew too big, buy what shrank. This notebook walks the full loop on a simple four-asset book.
#
# **What you'll learn**
# - How to turn market values into portfolio weights
# - How to compute a weighted (blended) portfolio return
# - How weights drift after a year, and the exact trades to rebalance to target
#

# %% [markdown]
# ## 1. The portfolio
#
# Four holdings with their current market values and the return each posted over the past year. Every code cell re-embeds this data so it runs on its own.
#

# %% Holdings & weights
# (ticker, market value $, annual return)
holdings = [
    ("EQTY", 40000.0,  0.18),   # equities
    ("BOND", 30000.0,  0.04),   # bonds
    ("GOLD", 20000.0, -0.06),   # gold
    ("CASH", 10000.0,  0.05),   # cash / money market
]

total = sum(mv for _, mv, _ in holdings)

print(f"{'Asset':<6} {'Value':>12} {'Weight':>9} {'Return':>9}")
print("-" * 38)
for tkr, mv, ret in holdings:
    w = mv / total
    print(f"{tkr:<6} {mv:>12,.2f} {w:>8.2%} {ret:>+9.2%}")
print("-" * 38)
print(f"{'TOTAL':<6} {total:>12,.2f} {1.0:>8.2%}")

# %% [markdown]
# ## 2. Weighted portfolio return
#
# The portfolio return is the sum of each weight times that asset's return — not a plain average. Each holding contributes in proportion to its size, so the big equity sleeve dominates.
#

# %% Weighted return
holdings = [
    ("EQTY", 40000.0,  0.18),
    ("BOND", 30000.0,  0.04),
    ("GOLD", 20000.0, -0.06),
    ("CASH", 10000.0,  0.05),
]

total = sum(mv for _, mv, _ in holdings)

print(f"{'Asset':<6} {'Weight':>9} {'Return':>9} {'Contribution':>13}")
print("-" * 40)
port_return = 0.0
for tkr, mv, ret in holdings:
    w = mv / total
    contrib = w * ret
    port_return += contrib
    print(f"{tkr:<6} {w:>8.2%} {ret:>+9.2%} {contrib:>+13.4%}")
print("-" * 40)
print(f"{'PORTFOLIO':<6} {'':>9} {'':>9} {port_return:>+13.4%}")

start_value = total
end_value = start_value * (1 + port_return)
print(f"\nStart value : ${start_value:,.2f}")
print(f"End value   : ${end_value:,.2f}")
print(f"Gain        : ${end_value - start_value:,.2f}  ({port_return:+.2%})")

# %% [markdown]
# ## 3. Weight drift after a year
#
# Because each asset returned something different, after a year the new market values imply **new weights**. The winners now take up more of the book than your target allocation, the losers less. We compare drifted weights against the targets.
#

# %% Drift vs target
holdings = [
    ("EQTY", 40000.0,  0.18),
    ("BOND", 30000.0,  0.04),
    ("GOLD", 20000.0, -0.06),
    ("CASH", 10000.0,  0.05),
]
# Target allocation we want to hold (sums to 1.0)
targets = {"EQTY": 0.40, "BOND": 0.30, "GOLD": 0.20, "CASH": 0.10}

start_total = sum(mv for _, mv, _ in holdings)
# market value after a year of returns
ending = [(t, mv * (1 + r)) for t, mv, r in holdings]
end_total = sum(mv for _, mv in ending)

print(f"{'Asset':<6} {'EndValue':>12} {'NewWt':>8} {'Target':>8} {'Drift':>8}")
print("-" * 46)
for tkr, mv in ending:
    new_w = mv / end_total
    tgt = targets[tkr]
    drift = new_w - tgt
    print(f"{tkr:<6} {mv:>12,.2f} {new_w:>7.2%} {tgt:>7.2%} {drift:>+8.2%}")
print("-" * 46)
print(f"{'TOTAL':<6} {end_total:>12,.2f}")
print("\nPositive drift = now OVER-weight (it outperformed); negative = under-weight.")

# %% [markdown]
# ## 4. Trades to rebalance
#
# To return to target, each holding's target dollar value is `target_weight × end_total`. The trade is `target_value − current_value`: a positive number means **buy**, negative means **sell**. The trades net to roughly zero — we fund buys by selling the over-weight winners.
#

# %% Rebalancing trades
holdings = [
    ("EQTY", 40000.0,  0.18),
    ("BOND", 30000.0,  0.04),
    ("GOLD", 20000.0, -0.06),
    ("CASH", 10000.0,  0.05),
]
targets = {"EQTY": 0.40, "BOND": 0.30, "GOLD": 0.20, "CASH": 0.10}

ending = [(t, mv * (1 + r)) for t, mv, r in holdings]
end_total = sum(mv for _, mv in ending)

print(f"{'Asset':<6} {'Current':>12} {'TargetVal':>12} {'Trade':>12} {'Action':>7}")
print("-" * 54)
total_trade = 0.0
for tkr, mv in ending:
    target_val = targets[tkr] * end_total
    trade = target_val - mv
    total_trade += trade
    action = "BUY" if trade > 0 else ("SELL" if trade < 0 else "HOLD")
    print(f"{tkr:<6} {mv:>12,.2f} {target_val:>12,.2f} {trade:>+12,.2f} {action:>7}")
print("-" * 54)
print(f"{'NET':<6} {end_total:>12,.2f} {end_total:>12,.2f} {total_trade:>+12,.2f}")
print("\nNet trade is ~0: rebalancing is self-funding. Sell the over-weight winners,")
print("use the proceeds to top up the under-weight holdings, and weights return to target.")

# %% [markdown]
# ---
# *— Fincept Notebook · part of Fincept Terminal. Edit any cell and press Ctrl+Enter to run.*
#

