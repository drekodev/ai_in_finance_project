"""Contrôles a posteriori du test (aucun choix n'en dépend) :
- correction de Holm des p-values de Diebold-Mariano (nombreuses comparaisons par période) ;
- biais de sélection : corrélation de rang validation / test, et écart entre le modèle choisi en validation et le meilleur au test.
Sorties : results/protocol/test_pvalues_holm.csv, results/protocol/selection_bias.csv.
Usage : python src/analysis/diagnostics.py"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
from evaluate import ROOT

OUT = os.path.join(ROOT, 'results', 'protocol')


def holm(p):
    """p-values ajustées de Holm (contrôle du risque de trouver au moins un faux gain parmi les comparaisons)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(np.isfinite(p))[0]
    run = 0.0
    for i, j in enumerate(idx[np.argsort(p[idx])]):
        run = max(run, min(1.0, (len(idx) - i) * p[j]))
        out[j] = run
    return out


def main():
    t = pd.read_csv(os.path.join(OUT, 'test_metrics.csv'))
    rows, bias = [], []
    for (m, e), q in t.groupby(['market', 'end']):
        q = q[~q.naive]
        rows.append(q[['market', 'end', 'model', 'p_vs_lear', 'p_vs_combo_actuelle']].assign(
            p_vs_lear_holm=holm(q.p_vs_lear), p_vs_combo_actuelle_holm=holm(q.p_vs_combo_actuelle)))
        lears = q[q.model.str.startswith('lear')]
        fin = q[q.model.str.startswith('final_combo')].iloc[0]
        bias.append(dict(market=m, end=end_label(e), n_modeles=len(q), spearman_val_test=spearmanr(q.MAE_val, q.MAE_test).correlation,
                         LEAR_choisi_MAE_test=lears.sort_values('MAE_val').iloc[0].MAE_test, meilleur_LEAR_MAE_test=lears.MAE_test.min(),
                         paire_finale_MAE_test=fin.MAE_test, meilleur_modele_MAE_test=q.MAE_test.min(),
                         meilleur_modele_test=q.sort_values('MAE_test').iloc[0].model))
    h = pd.concat(rows)
    h.to_csv(os.path.join(OUT, 'test_pvalues_holm.csv'), index=False)
    b = pd.DataFrame(bias)
    b.to_csv(os.path.join(OUT, 'selection_bias.csv'), index=False)
    pd.set_option('display.width', 250)
    print(b.round(3).to_string(index=False))


def end_label(e):
    return {'2023-06-30': 'crise', '2026-10-29': 'récente'}.get(e, e)


if __name__ == '__main__':
    main()
