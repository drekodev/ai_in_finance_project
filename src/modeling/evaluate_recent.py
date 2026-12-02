"""Évaluation sur données récentes (energy-charts) : pas de prévisions publiées, donc DNN = notre MLP.
Usage : python src/modeling/evaluate_recent.py <marché> <fin_test> [...]   ex. DE_recent 2023-06-30 DE_recent 2026-10-28
Écrit results/metrics_recent.csv et results/dm_tests_recent.csv."""
import os
import sys
import numpy as np
import pandas as pd
from evaluate import dm, adaptive_combo, ROOT
import epf


def evaluate(market, end):
    tag = f'{market}_{end}'
    data = pd.read_csv(os.path.join(ROOT, 'data', f'{market}.csv'), index_col=0, parse_dates=True)['Price']
    f = pd.DataFrame({m: pd.read_csv(os.path.join(ROOT, 'results', f'{tag}_{fn}.csv'), index_col=0, parse_dates=True)['Ensemble']
                      for m, fn in [('LEAR (nous)', 'lear'), ('DNN-MLP (nous)', 'dnn')]
                      if os.path.exists(os.path.join(ROOT, 'results', f'{tag}_{fn}.csv'))})
    # Données ajoutées : mêmes 4 fenêtres et même garde-fou que le LEAR de base, donc directement comparables
    for name, fn in [('LEAR + gaz/CO2', 'lear+fuels'), ('LEAR + prix voisins', 'lear+neighbors'), ('LEAR + tout', 'lear+all')]:
        p = os.path.join(ROOT, 'results', f'{tag}_{fn}.csv')
        if os.path.exists(p):
            f[name] = pd.read_csv(p, index_col=0, parse_dates=True)['Ensemble']
    real = data.reindex(f.index)
    lag1, lag7 = data.shift(24).reindex(f.index), data.shift(168).reindex(f.index)
    # J-1 : les heures UTC de J-1 qui appartiennent au jour local J sortent de l'enchère prévue -> même heure de J-2
    prev = f.index - pd.Timedelta(hours=24)
    late = np.asarray(epf.late_hours(prev.normalize()[::24])).ravel()
    lag1 = lag1.where(~late, data.shift(48).reindex(f.index))
    f.insert(0, 'Naive', np.where(f.index.dayofweek.isin([0, 5, 6]), lag7, lag1))
    if 'DNN-MLP (nous)' in f and 'LEAR (nous)' in f:
        f['Combo DNN+LEAR'] = (f['DNN-MLP (nous)'] + f['LEAR (nous)']) / 2
        f['Combo adaptatif DNN+LEAR'] = adaptive_combo(real.values, f['DNN-MLP (nous)'].values, f['LEAR (nous)'].values, gap=1)
    if 'DNN-MLP (nous)' in f and 'LEAR + tout' in f:
        f['Combo adaptatif DNN+(LEAR+tout)'] = adaptive_combo(real.values, f['DNN-MLP (nous)'].values, f['LEAR + tout'].values, gap=1)
    mae_sn = np.abs(real - lag7).mean()
    naive = np.abs(real - f['Naive']).mean()
    period = f'{f.index[0]:%Y-%m-%d} - {f.index[-1]:%Y-%m-%d}'
    rows, dms = [], []
    for c in f:
        e = real - f[c]
        mae = np.abs(e).mean()
        rows.append(dict(market=market, test=period, model=c, MAE=mae, rMAE=mae / mae_sn,
                         RMSE=np.sqrt((e ** 2).mean()), gain_vs_naive_pct=100 * (1 - mae / naive)))
        for ref in ('DNN-MLP (nous)', 'LEAR (nous)', 'Combo adaptatif DNN+LEAR'):
            if ref in f and c != ref and c != 'Naive':
                dms.append(dict(market=market, test=period, model=c, ref=ref,
                                p_better_than_ref=dm(real.values, f[ref].values, f[c].values)))
    return rows, dms


if __name__ == '__main__':
    a = sys.argv[1:]
    rows, dms = [], []
    for market, end in zip(a[::2], a[1::2]):
        r, d = evaluate(market, end)
        rows += r
        dms += d
    out = pd.DataFrame(rows).round(3)
    out.to_csv(os.path.join(ROOT, 'results', 'metrics_recent.csv'), index=False)
    pd.DataFrame(dms).round(4).to_csv(os.path.join(ROOT, 'results', 'dm_tests_recent.csv'), index=False)
    print(out.to_string())
    print(pd.DataFrame(dms).round(4).to_string())
