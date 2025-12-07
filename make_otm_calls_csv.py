import os, glob, math, pandas as pd
path = max(glob.glob(r"reports\run_*.csv"), key=os.path.getmtime)
df = pd.read_csv(path)

def safe(x): 
    try: 
        return float(x)
    except: 
        return float("nan")

df["mid"] = df["mid"].apply(safe)
df["spot"] = df["spot"].apply(safe)
df["strike"] = df["strike"].apply(safe)
df["mc_ev_long"] = df["mc_ev_long"].apply(safe)
df["edge_after_costs"] = df["edge_after_costs"].apply(safe)
df["delta"] = pd.to_numeric(df.get("delta"), errors="coerce")
df["dte"] = pd.to_numeric(df.get("dte"), errors="coerce")

out = (df
  .loc[
      (df["right"]=="C") &
      (df["dte"].between(21,60, inclusive="both")) &
      (df["strike"] >= 1.05*df["spot"]) &
      (df["mid"] >= 0.10) &
      (df["mc_ev_long"] > 0) &
      (df["edge_after_costs"] > 0)
  , [
      "symbol","expiry","dte","spot","right","strike","delta","mid","theo",
      "edge_after_costs","mc_fair_value","mc_ev_long","mc_prob_itm","open_interest","volume"
  ]].copy()
)

# Breakeven at expiry (approx): K + premium paid
out["breakeven_price"] = out["strike"] + out["mid"]

# Simple playbook columns
out["target_price_mid(+100%)"] = out["mid"]*2.0
out["time_stop_rule"] = (out["dte"] < 10).map({True:"Consider exit <+20% PnL", False:"Hold if thesis intact"})
out["exit_on_edge_flip"] = "Exit if mc_fair_value < mid 2 days"

fname = "reports\\otm_calls_" + os.path.basename(path)
out.to_csv(fname, index=False)
print(fname)
