"""Exploration des données (EDA) : distribution des prix, prix négatifs et pics, profils horaires, corrélations avec les
variables exogènes, valeurs manquantes. Figures dans figures/eda_*.png, tableaux dans results/eda_*.csv.
Usage : python src/analysis/eda.py"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
import epf
from evaluate import ROOT

FIG = os.path.join(ROOT, 'figures')
COL = {'DE_recent': '#2a78d6', 'FR_recent': '#eb6834'}
NAME = {'DE_recent': 'Allemagne', 'FR_recent': 'France'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.2})
# périodes du protocole : validation = 364 jours avant les 728 jours de test
PERIODS = {'crise': '2023-06-30', 'récente': '2026-10-29'}


def periods(end):
    e = pd.Timestamp(end)
    t0 = e - pd.Timedelta(days=epf.TEST_DAYS - 1)
    return t0 - pd.Timedelta(days=epf.VAL_DAYS), t0, e


def main():
    os.makedirs(FIG, exist_ok=True)
    data = {m: epf.load(m) for m in COL}

    # 1) prix journalier moyen dans le temps, périodes de validation / test
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, df in data.items():
        d = df['Price'].resample('D').mean()
        ax.plot(d.index, d.values, color=COL[m], lw=0.8, label=NAME[m])
    for k, end in PERIODS.items():
        v0, t0, e = periods(end)
        ax.axvspan(v0, t0, color='#999999', alpha=0.15, lw=0)
        ax.axvspan(t0, e, color='#999999', alpha=0.30, lw=0)
        ax.text(t0, ax.get_ylim()[1] * 0.95, f' test {k}', color=MUTED, fontsize=8, va='top')
    ax.set_ylabel('Prix moyen du jour (EUR/MWh)')
    ax.set_title('Prix day-ahead journaliers (gris clair : validation, gris foncé : test)', loc='left', color=INK)
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'eda_prix.png'), dpi=150); plt.close(fig)

    # 2) distribution horaire, prix négatifs et pics, par année
    rows = []
    for m, df in data.items():
        p = df['Price']
        for y, q in p.groupby(p.index.year):
            rows.append(dict(marché=NAME[m], année=y, moyenne=q.mean(), écart_type=q.std(), médiane=q.median(), min=q.min(),
                             max=q.max(), part_négatifs_pct=100 * (q < 0).mean(), part_sup_300_pct=100 * (q > 300).mean(),
                             asymétrie=q.skew(), aplatissement=q.kurt()))
    stats = pd.DataFrame(rows).round(2)
    stats.to_csv(os.path.join(ROOT, 'results', 'eda_stats_annuelles.csv'), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (m, df) in zip(axes, data.items()):
        p = df['Price'].clip(-200, 800)
        ax.hist(p, bins=200, color=COL[m], alpha=0.9)
        ax.set_yscale('log'); ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(f'{NAME[m]} : {100 * (df.Price < 0).mean():.1f} % des heures à prix négatif', loc='left', fontsize=10)
        ax.set_xlabel('Prix horaire (EUR/MWh, tronqué à [-200, 800])')
    axes[0].set_ylabel("Nombre d'heures (échelle log)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'eda_distribution.png'), dpi=150); plt.close(fig)

    # 3) profil horaire moyen : semaine / week-end, avant et après 2023 (essor du solaire)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (m, df) in zip(axes, data.items()):
        p = df['Price']
        for (lab, mask), ls in zip([('semaine', p.index.dayofweek < 5), ('week-end', p.index.dayofweek >= 5)], ['-', '--']):
            for yrs, a in [((2019, 2020), 0.45), ((2024, 2025), 1.0)]:
                q = p[mask & p.index.year.isin(range(yrs[0], yrs[1] + 1))]
                ax.plot(range(24), q.groupby(q.index.hour).mean(), ls, color=COL[m], alpha=a, label=f'{lab} {yrs[0]}-{yrs[1]}')
        ax.set_title(NAME[m], loc='left'); ax.set_xlabel('Heure'); ax.set_xticks(range(0, 24, 3))
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('Prix moyen (EUR/MWh)')
    fig.suptitle("Profil horaire moyen : le creux de midi (solaire) se creuse avec le temps", x=0.01, ha='left', color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'eda_profils.png'), dpi=150); plt.close(fig)

    # 4) corrélations prix / variables exogènes (Exog1 = charge prévue, Exog2 = éolien + solaire prévus), par année :
    #    la relation n'est pas stable (dérive), ce qui justifie une recalibration fréquente
    rows = []
    for m, df in data.items():
        for y, q in df.groupby(df.index.year):
            rows.append(dict(marché=NAME[m], année=y, corr_charge=q.Price.corr(q.Exog1), corr_ENR=q.Price.corr(q.Exog2),
                             corr_charge_résiduelle=q.Price.corr(q.Exog1 - q.Exog2),
                             corr_J_1=q.Price.corr(q.Price.shift(24)), corr_J_7=q.Price.corr(q.Price.shift(168))))
    corr = pd.DataFrame(rows).round(3)
    corr.to_csv(os.path.join(ROOT, 'results', 'eda_correlations.csv'), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (m, df) in zip(axes, data.items()):
        q = df[df.index.year >= 2024]
        ax.scatter(q.Exog1 - q.Exog2, q.Price.clip(-200, 400), s=1, alpha=0.15, color=COL[m], rasterized=True)
        r = q.Price.corr(q.Exog1 - q.Exog2)
        ax.set_title(f'{NAME[m]} (2024-2026) : corrélation {r:.2f}', loc='left', fontsize=10)
        ax.set_xlabel('Charge résiduelle prévue = charge - éolien - solaire (MW)')
    axes[0].set_ylabel('Prix horaire (EUR/MWh)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'eda_charge_residuelle.png'), dpi=150); plt.close(fig)

    # 5) valeurs manquantes dans les données horaires (avant tout remplissage du modèle)
    miss = pd.DataFrame({NAME[m]: df.isna().sum() for m, df in data.items()})
    full = {m: pd.date_range(df.index[0], df.index[-1], freq='h') for m, df in data.items()}
    miss.loc['heures absentes de l’index'] = [len(full[m]) - len(data[m]) for m in COL]
    miss.loc['heures totales'] = [len(data[m]) for m in COL]
    miss.to_csv(os.path.join(ROOT, 'results', 'eda_manquants.csv'))
    st = stationarity(data)
    print(stats.to_string(index=False), '\n\n', corr.to_string(index=False), '\n\n', miss.to_string(), '\n\n',
          st.to_string(index=False))


def stationarity(data):
    """Tests ADF (H0 : racine unitaire) et KPSS (H0 : stationnarité) sur le prix moyen journalier, comme le recommande
    le cours 7. ADF : constante, 7 retards. KPSS : autour d'une constante, puis d'une tendance, nombre de retards
    automatique. Les deux tests sont complémentaires : la conclusion utile vient de leur combinaison."""
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss
    rows = []
    for m, df in data.items():
        p = df['Price'].resample('D').mean().dropna()
        for lab, s in [('2018-2026', p), ('07/2023-2026', p[p.index >= '2023-07-01'])]:
            adf = adfuller(s, maxlag=7, autolag=None, regression='c', result_object=False)
            with warnings.catch_warnings():  # KPSS avertit quand la p-value sort de sa table (< 0,01 ou > 0,10)
                warnings.simplefilter('ignore')
                kc, kt = kpss(s, regression='c', nlags='auto'), kpss(s, regression='ct', nlags='auto')
            rows.append(dict(marché=NAME[m], période=lab, ADF_stat=adf[0], ADF_seuil_5pct=adf[4]['5%'], ADF_p=adf[1],
                             KPSS_niveau_stat=kc[0], KPSS_niveau_seuil_5pct=kc[3]['5%'], KPSS_niveau_p=kc[1],
                             KPSS_tendance_stat=kt[0], KPSS_tendance_seuil_5pct=kt[3]['5%'], KPSS_tendance_p=kt[1]))
    st = pd.DataFrame(rows).round(3)
    st.to_csv(os.path.join(ROOT, 'results', 'eda_stationnarite.csv'), index=False)
    return st


if __name__ == '__main__':
    main()
