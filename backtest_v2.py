#!/usr/bin/env python3
"""
Backtest : EMA 50/100/200 + Ichimoku, achats long uniquement, daily et weekly.

Toutes les règles sont évaluées à la CLÔTURE de la bougie ; l'ordre est exécuté
à l'OUVERTURE de la bougie suivante (comme dans la vraie vie avec une alerte).

  ema         entrée : clôture > EMA50 > EMA100 > EMA200      sortie : clôture < EMA100
  ichimoku    entrée : clôture > nuage, Tenkan > Kijun,
                       Chikou libre (clôture > clôture d'il y a 26 bougies)
                                                              sortie : clôture < Kijun
  combo       entrée : EMA ET Ichimoku                        sortie : clôture < Kijun
  combo_lent  entrée : EMA ET Ichimoku                        sortie : clôture < EMA100
  ema20_50_100 entrée : EMA20 ET EMA50 sont TOUTES LES DEUX passées au-dessus de l'EMA100
                sortie : EMA20 ET EMA50 sont TOUTES LES DEUX repassées en dessous de l'EMA100

L'entrée se déclenche au moment où la condition DEVIENT vraie (pas si elle l'est déjà).
Portefeuille = capital réparti à parts égales entre tous les tickers (cash quand pas de position).

Usage :
    python backtest.py --demo                      # test du code sur données bidon
    python backtest.py --tickers tickers.txt       # vrai backtest (Yahoo Finance)
    python backtest.py --split 2018-01-01          # compare avant / après cette date
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STRATS = {
    "ema": "EMA 50>100>200",
    "ichimoku": "Ichimoku",
    "combo": "EMA+Ichi (sortie Kijun)",
    "combo_lent": "EMA+Ichi (sortie EMA100)",
    "ema20_50_100": "EMA20&50 vs EMA100",
}
PPY = {"D": 252, "W": 52}          # bougies par an
MIN_BARS = {"D": 450, "W": 300}    # historique minimum pour garder un ticker
WARM = 200                         # bougies d'échauffement (EMA 200) exclues des stats


# ----------------------------------------------------------------- données
def lire_tickers(path):
    out = []
    for ligne in Path(path).read_text().splitlines():
        t = ligne.split("#")[0].strip()
        if t:
            out.append(t)
    return out


def telecharger(tickers, start):
    import yfinance as yf

    data = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, interval="1d", auto_adjust=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {t} : {e}")
            continue
        if df is None or df.empty:
            print(f"  ! {t} : pas de données (ticker valide ?)")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        data[t] = df[["Open", "High", "Low", "Close"]].dropna()
    return data


def donnees_demo(n=12, bars=5000, seed=1):
    """Marchés aléatoires : sert uniquement à vérifier que le code tourne."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=bars)
    data = {}
    for k in range(n):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, bars)))
        o = c * np.exp(rng.normal(0, 0.003, bars))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, bars)))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, bars)))
        data[f"DEMO{k}"] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)
    return data


def en_hebdo(df):
    return (
        df.resample("W-FRI")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )


# ------------------------------------------------------------- indicateurs
def indicateurs(df):
    c, h, l = df["Close"], df["High"], df["Low"]
    ind = pd.DataFrame(index=df.index)
    for n in (20, 50, 100, 200):
        ind[f"e{n}"] = c.ewm(span=n, adjust=False, min_periods=n).mean()
    ind["tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    ind["kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    # Le nuage est projeté 26 bougies dans le futur : à la date t on compare
    # donc avec la valeur calculée il y a 26 bougies (aucune triche sur le futur).
    sa = ((ind["tenkan"] + ind["kijun"]) / 2).shift(26)
    sb = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    ind["nuage_haut"] = pd.concat([sa, sb], axis=1).max(axis=1, skipna=False)
    # Chikou libre : clôture actuelle au-dessus du prix d'il y a 26 bougies
    ind["chikou_ok"] = c > c.shift(26)
    return ind


def signaux(df, ind, strat):
    c = df["Close"]

    if strat == "ema20_50_100":
        # Achat : EMA20 ET EMA50 toutes les deux au-dessus de l'EMA100 (au moment où ça devient vrai)
        # Vente : EMA20 ET EMA50 toutes les deux repassées en dessous de l'EMA100
        haut = (ind["e20"] > ind["e100"]) & (ind["e50"] > ind["e100"])
        bas = (ind["e20"] < ind["e100"]) & (ind["e50"] < ind["e100"])
        return haut & ~haut.shift(1, fill_value=False), bas

    ema_ok = (c > ind["e50"]) & (ind["e50"] > ind["e100"]) & (ind["e100"] > ind["e200"])
    ichi_ok = (c > ind["nuage_haut"]) & (ind["tenkan"] > ind["kijun"]) & ind["chikou_ok"]
    sort_ema = c < ind["e100"]
    sort_ichi = c < ind["kijun"]

    if strat == "ema":
        etat, sortie = ema_ok, sort_ema
    elif strat == "ichimoku":
        etat, sortie = ichi_ok, sort_ichi
    elif strat == "combo":
        etat, sortie = ema_ok & ichi_ok, sort_ichi
    elif strat == "combo_lent":
        etat, sortie = ema_ok & ichi_ok, sort_ema
    else:
        raise ValueError(strat)

    entree = etat & ~etat.shift(1, fill_value=False)
    return entree, sortie


# ------------------------------------------------------------------ moteur
def backtest(df, entree, sortie, lev, cout, fin_par_barre):
    """Retourne (rendements par bougie, liste de trades) pour un ticker."""
    o, c = df["Open"].to_numpy(), df["Close"].to_numpy()
    en, ex = entree.to_numpy(), sortie.to_numpy()
    idx = df.index
    n = len(df)
    rets = np.zeros(n)
    inpos = np.zeros(n)
    trades = []
    holding = pend_in = pend_out = False
    mult, bars, date_in = 1.0, 0, None

    for i in range(1, n):
        raw, frais = None, 0.0
        if pend_in:                      # achat à l'ouverture
            holding, pend_in = True, False
            raw, frais = c[i] / o[i] - 1, cout
            mult, bars, date_in = 1.0, 0, idx[i]
        elif pend_out:                   # vente à l'ouverture
            raw, frais = o[i] / c[i - 1] - 1, cout
        elif holding:
            raw = c[i] / c[i - 1] - 1

        if raw is not None:
            r = lev * raw - (lev - 1) * fin_par_barre - lev * frais
            r = max(r, -1.0)             # on ne peut pas perdre plus que la mise
            rets[i] = r
            inpos[i] = 1.0
            mult *= 1 + r
            bars += 1
            if pend_out:
                trades.append({"entree": date_in, "sortie": idx[i],
                               "rendement": mult - 1, "barres": bars, "ouvert": False})
                holding = pend_out = False

        # signaux de fin de bougie -> exécutés à l'ouverture suivante
        if holding and ex[i]:
            pend_out = True
        elif not holding and en[i]:
            pend_in = True

    if holding:                          # position encore ouverte à la fin
        trades.append({"entree": date_in, "sortie": idx[-1],
                       "rendement": mult - 1, "barres": bars, "ouvert": True})
    return pd.Series(rets, index=idx), trades, pd.Series(inpos, index=idx)


def lancer(data, tf, strat, lev, cout, fin):
    rets, trades, pos = {}, [], {}
    for t, df in data.items():
        if len(df) < MIN_BARS[tf]:
            continue
        ind = indicateurs(df)
        ent, sor = signaux(df, ind, strat)
        r, tr, ip = backtest(df, ent, sor, lev, cout, fin / PPY[tf])
        r.iloc[:WARM] = np.nan           # on ne compte pas la période d'échauffement
        ip.iloc[:WARM] = np.nan
        rets[t] = r
        pos[t] = ip
        for x in tr:
            if x["entree"] >= df.index[WARM]:
                trades.append({**x, "ticker": t})
    return pd.DataFrame(rets), pd.DataFrame(trades), pd.DataFrame(pos)


def buy_and_hold(data, tf):
    rets = {}
    for t, df in data.items():
        if len(df) < MIN_BARS[tf]:
            continue
        r = df["Close"].pct_change()
        r.iloc[:WARM] = np.nan
        rets[t] = r
    return pd.DataFrame(rets).mean(axis=1, skipna=True)


# ----------------------------------------------------------------- mesures
def mesures(r, ppy):
    r = r.dropna()
    if len(r) < 20:
        return {"CAGR": np.nan, "MaxDD": np.nan, "Sharpe": np.nan}
    eq = (1 + r).cumprod()
    annees = len(r) / ppy
    vol = r.std() * np.sqrt(ppy)
    return {
        "CAGR": eq.iloc[-1] ** (1 / annees) - 1,
        "MaxDD": (eq / eq.cummax() - 1).min(),
        "Sharpe": (r.mean() * ppy / vol) if vol > 0 else np.nan,
    }


def stats_trades(tr):
    if tr.empty:
        return {"Trades": 0, "Gagnants": np.nan, "RdtMoy": np.nan, "PF": np.nan, "Durée": np.nan}
    g = tr.loc[tr["rendement"] > 0, "rendement"].sum()
    p = -tr.loc[tr["rendement"] <= 0, "rendement"].sum()
    return {
        "Trades": len(tr),
        "Gagnants": (tr["rendement"] > 0).mean(),
        "RdtMoy": tr["rendement"].mean(),
        "PF": g / p if p > 0 else np.nan,
        "Durée": tr["barres"].mean(),
    }


def ligne(label, tf, lev, port, tr, split, investi=None):
    ppy = PPY[tf]
    row = {"TF": tf, "Stratégie": label, "Levier": lev, "Investi": investi}
    row.update(stats_trades(tr))
    row.update(mesures(port, ppy))
    if split:
        s = pd.Timestamp(split)
        a = mesures(port[port.index < s], ppy)
        b = mesures(port[port.index >= s], ppy)
        row["CAGR avant"], row["CAGR après"] = a["CAGR"], b["CAGR"]
    return row


def afficher(df):
    f = df.copy()
    for col in ("Investi", "Gagnants", "RdtMoy", "CAGR", "MaxDD", "CAGR avant", "CAGR après"):
        if col in f:
            f[col] = (f[col] * 100).round(1).astype(str) + "%"
    for col in ("PF", "Sharpe", "Durée"):
        if col in f:
            f[col] = f[col].round(2)
    print(f.to_string(index=False))


# -------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tickers", default="tickers.txt")
    p.add_argument("--start", default="2005-01-01", help="début de l'historique téléchargé")
    p.add_argument("--cout", type=float, default=0.001, help="frais+spread par côté (0.001 = 0,1 %%)")
    p.add_argument("--fin", type=float, default=0.04, help="coût annuel du financement du levier")
    p.add_argument("--leviers", type=float, nargs="+", default=[1, 2])
    p.add_argument("--split", default=None, help="date de coupure ex. 2018-01-01 (avant / après)")
    p.add_argument("--demo", action="store_true", help="données aléatoires, pour tester le code")
    p.add_argument("--sortie", default="resultats")
    a = p.parse_args()

    out = Path(a.sortie)
    out.mkdir(exist_ok=True)

    if a.demo:
        print("MODE DEMO : données aléatoires, les résultats ne veulent RIEN dire.\n")
        daily = donnees_demo()
    else:
        tickers = lire_tickers(a.tickers)
        print(f"Téléchargement de {len(tickers)} tickers...")
        daily = telecharger(tickers, a.start)
        print(f"{len(daily)} tickers OK.\n")
    if not daily:
        raise SystemExit("Aucune donnée.")

    univers = {"D": daily, "W": {t: en_hebdo(df) for t, df in daily.items()}}
    lignes, tous_trades, courbes = [], [], {}

    for tf, data in univers.items():
        bh = buy_and_hold(data, tf)
        lignes.append(ligne("Buy & Hold (équipondéré)", tf, 1, bh, pd.DataFrame(), a.split, 1.0))
        courbes[(tf, "Buy & Hold")] = bh
        for strat, nom in STRATS.items():
            for lev in a.leviers:
                rets, tr, pos = lancer(data, tf, strat, lev, a.cout, a.fin)
                if rets.empty:
                    continue
                port = rets.mean(axis=1, skipna=True)
                lignes.append(ligne(nom, tf, lev, port, tr, a.split, pos.mean().mean()))
                if lev == a.leviers[0]:
                    courbes[(tf, nom)] = port
                if not tr.empty:
                    tous_trades.append(tr.assign(TF=tf, strat=strat, levier=lev))

    res = pd.DataFrame(lignes)
    print("=" * 100)
    afficher(res)
    print("=" * 100)
    print(f"Frais : {a.cout*100:.2f} % par côté | financement levier : {a.fin*100:.1f} %/an | "
          f"exécution à l'ouverture suivante")

    res.to_csv(out / "resume.csv", index=False)
    if tous_trades:
        pd.concat(tous_trades).to_csv(out / "trades.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for tf in univers:
            plt.figure(figsize=(10, 5))
            for (t, nom), r in courbes.items():
                if t == tf:
                    plt.plot((1 + r.dropna()).cumprod(), label=nom,
                             lw=2.5 if nom == "Buy & Hold" else 1.2,
                             color="black" if nom == "Buy & Hold" else None)
            plt.yscale("log")
            plt.title(f"Capital (base 1, échelle log) – {'daily' if tf == 'D' else 'weekly'}, levier x{a.leviers[0]:g}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(out / f"equity_{tf}.png", dpi=120)
            plt.close()
    except ImportError:
        pass

    print(f"\nFichiers écrits dans {out}/ (resume.csv, trades.csv, equity_*.png)")


if __name__ == "__main__":
    main()
