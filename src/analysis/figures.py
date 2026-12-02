"""Figures de résultats (partie 3) dans figures/ :
- res_sources_val.png : gain de MAE de validation de chaque source ajoutée seule à LEAR + tout (choix des données) ;
- res_test_mae.png : MAE de test des principaux modèles en période récente, naïfs compris ;
- res_prevision_semaine.png : prix réels et prévus sur une semaine du test ;
- res_importance.png : importance par groupe (LEAR et LightGBM, results/interpret/).
Usage : python src/analysis/figures.py [val|test|interpret]"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
from evaluate import ROOT
import eda   # même style graphique

OUT = os.path.join(ROOT, 'results', 'protocol')
PER = [('DE_recent', '2026-10-29', 'Allemagne'), ('FR_recent', '2026-10-29', 'France')]   # période récente : le modèle en service aujourd'hui
NAMES = {'coal': 'charbon', 'brent': 'Brent', 'intraday': 'intraday DE', 'avail+nuke': 'disponibilités / nucléaire',
         'hydro': 'réservoirs', 'flows': 'flux', 'calendar': 'calendrier', 'fc_neighbors': 'prévisions des voisins',
         'split_res': 'éolien séparé', 'outages': 'indisponibilités annoncées', 'outages_nb': 'indisponibilités des voisins',
         'outages_tx': 'indisponibilités de lignes', 'fc_neighbors2': "prévisions d'autres voisins", 'flowbased': 'flow-based (JAO)',
         'ch_price': 'prix suisse de J', 'gb_price': 'prix britannique de J', 'school': 'vacances scolaires',
         'tso_err': 'erreurs des prévisions (J-2)', 'agsi': 'stocks de gaz', 'reserves': 'prix des réserves',
         'eua_auction': 'enchère de CO2', 'tempo': 'jours Tempo', 'neighbors+the+eua': 'THE + EUA (au lieu de TTF + KRBN)'}
NAMES.update(neighbors='prix J-1 des voisins', the='gaz THE', eua='CO2 (EUA)', ttf='gaz TTF', krbn='carbone (KRBN)',
             avail='disponibilités DE', nuke='nucléaire FR', heure='heure (LightGBM)')
SHORT = lambda k: NAMES.get(k, k.split(' (')[0]).replace('éolien et solaire prévus', 'éolien + solaire prévus')
GOOD = '#2a78d6'


def sources():
    """Une ligne par source, une colonne par période : gain de MAE de validation, retenue ou non par la règle."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    tabs = [pd.read_csv(os.path.join(OUT, f'val_lear_{m}_{e}.csv'), index_col=0) for m, e, _ in PER]
    chs = [json.load(open(os.path.join(OUT, f'choices_{m}_{e}.json'), encoding='utf-8')) for m, e, _ in PER]
    name = lambda g: f'lear+{g}' if g == 'neighbors+the+eua' else f'lear+all+{g}'
    gain = pd.DataFrame({n: {k: t.gain_pct.get(name(k), np.nan) for k in NAMES if name(k) in t.index} for t, (_, _, n) in zip(tabs, PER)})
    gain = gain.loc[gain.mean(axis=1).sort_values(ascending=False).index]
    kept = [set(c['kept']) | ({c['swap']} if c['swap'] else set()) for c in chs]
    cmap = LinearSegmentedColormap.from_list('gain', ['#c8502a', '#f2f1ee', '#2a78d6'])
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(np.ma.masked_invalid(gain.values), cmap=cmap, norm=TwoSlopeNorm(0, -5, 5), aspect='auto')
    ax.set_xticks(range(len(PER)), gain.columns)
    ax.set_yticks(range(len(gain)), [NAMES[k] for k in gain.index])
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, g in enumerate(gain.index):
        for j in range(len(PER)):
            v = gain.iat[i, j]
            txt = '–' if np.isnan(v) else f'{v:+.1f}'.replace('.', ',')
            on = g in kept[j]
            ax.text(j, i, txt + (' ●' if on else ''), ha='center', va='center', fontsize=9, fontweight='bold' if on else 'normal',
                    color='white' if abs(v) > 3.5 else eda.INK)
    fig.suptitle('Gain de MAE de validation de chaque source ajoutée seule à LEAR + tout (%)\n● retenue : baisse d\'au moins 0,5 %, ou baisse avec p < 0,10',
                 x=0.01, ha='left', color=eda.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(eda.FIG, 'res_sources_val.png'), dpi=150)
    plt.close(fig)


SHOW = {'Modèle final': 'Modèle final (LEAR + LightGBM + DNN)', 'Combinaison finale (paire)': 'Paire',
        'LEAR final': 'LEAR + données retenues', "Modèle d'arbres du trio": 'LightGBM', 'DNN du trio': 'DNN', 'LEAR de base': 'LEAR de base',
        'Régression AR horaire (364 j)': 'Meilleur naïf (régression AR)', 'Naïf J-1': 'Naïf J-1'}


def test_mae():
    """MAE de test en période récente : modèle en service aujourd'hui, modèles qui le composent et références."""
    t = pd.read_csv(os.path.join(OUT, 'test_roles.csv'))
    keys = list(SHOW)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (m, name) in zip(axes, [('DE_recent', 'Allemagne'), ('FR_recent', 'France')]):
        s = t[(t.market == m) & (t.end == '2026-10-29')].set_index('role').MAE.reindex(keys)
        col = ['#999999' if k in ('Naïf J-1', 'Régression AR horaire (364 j)') else '#1b9e77' if k == 'Modèle final' else eda.COL[m] for k in keys]
        ax.barh([SHOW[k] for k in keys], s.values, color=col, height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + 0.3, i, f'{v:.1f}'.replace('.', ','), va='center', fontsize=8, color=eda.INK)
        ax.set_title(name, loc='left')
        ax.set_xlabel('MAE de test (EUR/MWh)')
    fig.suptitle('Erreur moyenne au test, 11/2024-10/2026 ; gris : naïfs ; vert : modèle final', x=0.01, ha='left', color=eda.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(eda.FIG, 'res_test_mae.png'), dpi=150)
    plt.close(fig)


def forecast_week(market='DE_recent', end='2026-10-29'):
    """Prévisions et prix réels sur la semaine du test qui contient le prix le plus bas (pics et prix négatifs)."""
    import epf
    import protocol as P
    epf.END = end
    real = epf.load(market)['Price'].values[-(P.VAL + P.TEST):]
    idx = epf.load(market).index[-(P.VAL + P.TEST):]
    with open(os.path.join(OUT, f'choices_{market}_{end}.json'), encoding='utf-8') as fh:
        ch = json.load(fh)
    s = lambda m: P.series(market, end, m, ch['clip'], 'all')
    c = ch['trio_combo']
    f = {'LEAR de base': s('lear'), 'LEAR + données retenues': s(ch['final_lear']),
         'LEAR + LightGBM + DNN': P.combo_n(real, [s(x) for x in c['models']], c['window'])}
    test = pd.Series(real[P.VAL:], index=idx[P.VAL:])
    day = test.idxmin().normalize()
    a = day - pd.Timedelta(days=day.dayofweek)   # lundi de la semaine
    w = (idx >= a) & (idx < a + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(idx[w], real[w], color=eda.INK, lw=1.6, label='Prix réel')
    for (k, v), colr, ls in zip(f.items(), ['#999999', '#eb6834', '#2a78d6'], [':', '--', '-']):
        mae = np.abs(v[w] - real[w]).mean()
        ax.plot(idx[w], v[w], ls, color=colr, lw=1.3, label=f'{k} (MAE de la semaine {mae:.1f})'.replace('.', ','))
    ax.axhline(0, color=eda.MUTED, lw=0.6)
    ax.set_ylabel('EUR/MWh')
    ax.set_title(f'{eda.NAME[market]} : semaine du {a:%d/%m/%Y} (test), prix horaires réels et prévus la veille', loc='left', color=eda.INK)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(eda.FIG, 'res_prevision_semaine.png'), dpi=150)
    plt.close(fig)


def importance():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for j, (m, e, name) in enumerate(PER):
        for i, kind in enumerate(('lear', 'gbm')):
            p = os.path.join(ROOT, 'results', 'interpret', f'{kind}_{m}_{e}.csv')
            ax = axes[i, j]
            if not os.path.exists(p):
                ax.axis('off')
                continue
            s = pd.read_csv(p, index_col=0)['part_importance_pct'].sort_values().tail(8)
            ax.barh([SHORT(k) for k in s.index], s.values, color=GOOD, height=0.6)
            ax.set_title(f'{name} : {"LEAR" if kind == "lear" else "LightGBM (SHAP)"}', loc='left', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.set_xlabel("Part de l'importance (%)", fontsize=8)
    fig.suptitle("Importance de chaque groupe de données (LEAR : hausse de l'erreur quand le groupe est mélangé ; LightGBM : SHAP)",
                 x=0.01, ha='left', color=eda.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(eda.FIG, 'res_importance.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    {'val': sources, 'test': lambda: (test_mae(), forecast_week()), 'interpret': importance}[sys.argv[1] if len(sys.argv) > 1 else 'val']()
