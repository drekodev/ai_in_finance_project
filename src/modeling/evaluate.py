"""Évalue les prévisions : benchmarks publiés (DNN/LEAR epftoolbox), nos reproductions et nos améliorations.
Écrit results/metrics.csv et results/dm_tests.csv."""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
MARKETS = ['NP', 'PJM', 'FR', 'BE', 'DE']


def dm(real, f1, f2):
    """Test de Diebold-Mariano multivarié (norme 1 sur les 24 h), H1 : f2 plus précis que f1."""
    d = np.abs(real - f1).reshape(-1, 24).mean(1) - np.abs(real - f2).reshape(-1, 24).mean(1)
    stat = d.mean() / np.sqrt(d.var(ddof=0) / len(d))
    return 1 - norm.cdf(stat)


def adaptive_combo(real, a, b, window=28, gap=0):
    """Poids inverses de la MAE de chaque modèle par heure sur les `window` jours précédents, en sautant les `gap`
    derniers : seules les erreurs connues au moment de la prévision (gap = 1 pour les jours UTC, voir epf.gap).
    Moyenne simple au départ."""
    ea = np.abs(real - a).reshape(-1, 24)
    eb = np.abs(real - b).reshape(-1, 24)
    A, B = a.reshape(-1, 24), b.reshape(-1, 24)
    out = (A + B) / 2
    for d in range(window + gap, len(A)):
        ma, mb = ea[d - gap - window:d - gap].mean(0), eb[d - gap - window:d - gap].mean(0)
        w = (1 / ma) / (1 / ma + 1 / mb)
        out[d] = w * A[d] + (1 - w) * B[d]
    return out.ravel()


def forecasts(market):
    paper = pd.read_csv(os.path.join(ROOT, 'forecasts_paper', f'{market}.csv'), index_col=0, parse_dates=True)
    data = pd.read_csv(os.path.join(ROOT, 'data', f'{market}.csv'), index_col=0, parse_dates=True).iloc[:, 0]
    real = paper['Real price']
    f = pd.DataFrame(index=real.index)
    # Naïf de l'article : J-7 lundi, samedi, dimanche ; J-1 sinon
    lag1, lag7 = data.shift(24).reindex(real.index), data.shift(168).reindex(real.index)
    wk = real.index.dayofweek.isin([0, 5, 6])
    f['Naive'] = np.where(wk, lag7, lag1)
    f['DNN (article)'] = paper['DNN Ensemble']
    f['LEAR (article)'] = paper['LEAR Ensemble']
    for name, fn in [('LEAR (nous)', 'lear'), ('LEAR-X voisin (nous)', 'learx'), ('LightGBM (nous)', 'lgbm')]:
        p = os.path.join(ROOT, 'results', f'{market}_{fn}.csv')
        if os.path.exists(p):
            f[name] = pd.read_csv(p, index_col=0, parse_dates=True)['Ensemble'].values
    # Combinaisons construites avec le LEAR publié (meilleur que nos variantes)
    lear = f['LEAR (article)']
    f['Combo DNN+LEAR'] = (f['DNN (article)'] + lear) / 2
    f['Combo adaptatif DNN+LEAR'] = adaptive_combo(real.values, f['DNN (article)'].values, lear.values)
    if 'LightGBM (nous)' in f:
        f['Combo DNN+LEAR+LGBM'] = (f['DNN (article)'] + lear + f['LightGBM (nous)']) / 3
    return real, lag7, f


def main():
    rows, dms = [], []
    for m in MARKETS:
        real, lag7, f = forecasts(m)
        mae_sn = np.abs(real - lag7).mean()   # dénominateur rMAE (naïf saisonnier hebdo, comme epftoolbox)
        naive_mae = np.abs(real - f['Naive']).mean()
        for c in f:
            e = real - f[c]
            mae = np.abs(e).mean()
            rows.append(dict(market=m, model=c, MAE=mae, rMAE=mae / mae_sn,
                             sMAPE=100 * np.mean(2 * np.abs(e) / (np.abs(real) + np.abs(f[c]))),
                             RMSE=np.sqrt((e ** 2).mean()), gain_vs_naive_pct=100 * (1 - mae / naive_mae)))
            if c != 'DNN (article)':
                dms.append(dict(market=m, model=c, p_better_than_DNN=dm(real.values, f['DNN (article)'].values, f[c].values),
                                p_DNN_better=dm(real.values, f[c].values, f['DNN (article)'].values)))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(os.path.join(ROOT, 'results', 'metrics.csv'), index=False)
    pd.DataFrame(dms).round(4).to_csv(os.path.join(ROOT, 'results', 'dm_tests.csv'), index=False)
    print(out.pivot(index='model', columns='market', values='MAE').to_string())
    print(out.pivot(index='model', columns='market', values='gain_vs_naive_pct').to_string())
    print(pd.DataFrame(dms).round(4).to_string())


if __name__ == '__main__':
    main()
