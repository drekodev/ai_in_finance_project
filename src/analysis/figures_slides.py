"""Figures de la présentation (figures/slides/*.png), dans un style commun au deck.
Relit uniquement des résultats déjà calculés (données, results/protocol, results/interpret) : aucun calcul lourd.
Usage : python src/analysis/figures_slides.py"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
import epf
from evaluate import ROOT
from figures import NAMES, SHORT

OUT = os.path.join(ROOT, 'results', 'protocol')
FIG = os.path.join(ROOT, 'figures', 'slides')
END = '2026-10-29'
MK = {'DE_recent': 'Allemagne', 'FR_recent': 'France'}

# palette du deck
NAVY, AMBER, INK, MUTED, GRID = '#0E1E36', '#F2A900', '#1E2A3B', '#5B6677', '#E6E9EE'
DE, FR, GREY, LIGHT = '#3B82D6', '#E2623A', '#B4BCC8', '#F4F6F9'
COL = {'DE_recent': DE, 'FR_recent': FR}
for f in ('Calibri', 'Carlito', 'DejaVu Sans'):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        FONT = f
        break
plt.rcParams.update({'font.family': FONT, 'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'xtick.major.size': 0, 'ytick.major.size': 0,
                     'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
                     'legend.frameon': False, 'savefig.dpi': 200, 'savefig.transparent': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.axisbelow': True, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5})
fr = lambda v, d=1: f'{v:.{d}f}'.replace('.', ',')


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def load(m):
    epf.END = END
    return epf.load(m)


def prix():
    """Prix moyen journalier 2018-2026, validation et test de la période récente."""
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    v0, t0 = pd.Timestamp('2023-11-03'), pd.Timestamp('2024-11-01')
    ax.axvspan(v0, t0, color=AMBER, alpha=0.12, lw=0)
    ax.axvspan(t0, pd.Timestamp(END), color=AMBER, alpha=0.28, lw=0)
    ax.axvspan(pd.Timestamp('2021-07-01'), pd.Timestamp('2023-06-30'), color=GREY, alpha=0.18, lw=0)
    for m in ('FR_recent', 'DE_recent'):
        d = load(m)['Price'].resample('D').mean()
        ax.plot(d.index, d.values, color=COL[m], lw=1.0, label=MK[m])
    ax.text(pd.Timestamp('2021-08-01'), 760, "crise de l'énergie\n(gaz × 10)", color=MUTED, fontsize=10, va='top')
    ax.text(v0 + pd.Timedelta(days=15), 760, 'validation', color='#9A6B00', fontsize=10, va='top', fontweight='bold')
    ax.text(t0 + pd.Timedelta(days=15), 760, 'test (2 ans)', color='#9A6B00', fontsize=10, va='top', fontweight='bold')
    ax.set_ylim(-80, 780)
    ax.set_ylabel('€/MWh (moyenne du jour)')
    ax.legend(loc='upper left', fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    save(fig, 'prix.png')


def profils():
    """Profil horaire moyen (heure de Paris), jours ouvrés : le creux solaire de midi."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), sharey=True)
    for ax, m in zip(axes, MK):
        p = load(m)['Price']
        p.index = p.index.tz_localize('UTC').tz_convert('Europe/Paris')
        for (a, b), alpha, lw in [(('2019', '2020'), 0.35, 2), (('2025', '2026'), 1, 2.8)]:
            q = p[a:b]
            q = q[q.index.dayofweek < 5]
            s = q.groupby(q.index.hour).mean()
            ax.plot(s.index, s.values, color=COL[m], alpha=alpha, lw=lw, label=f'{a}-{b}')
        ax.set_title(MK[m], loc='left')
        ax.set_xticks([0, 6, 12, 18, 23], ['0h', '6h', '12h', '18h', '23h'])
        ax.legend(loc='upper left', fontsize=9)
    axes[0].set_ylabel('€/MWh (jours ouvrés)')
    axes[0].annotate('creux solaire', xy=(13, 62), xytext=(8.5, 25), color=INK, fontsize=10,
                     arrowprops=dict(arrowstyle='->', color=INK, lw=1))
    save(fig, 'profils.png')


def residuelle():
    """Prix horaire contre charge résiduelle prévue (charge - éolien - solaire), Allemagne 2024-2026."""
    df = load('DE_recent')['2024-11-01':]
    x, y = (df.Exog1 - df.Exog2) / 1000, df.Price
    r = np.corrcoef(x, y)[0, 1]
    keep = y.between(-150, 400)
    x, y = x[keep], y[keep]
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    hb = ax.hexbin(x, y, gridsize=45, cmap='Blues', mincnt=1, bins='log', linewidths=0)
    ax.set_xlabel('Charge résiduelle prévue (GW)', fontsize=9)
    ax.set_ylabel('Prix horaire (€/MWh)', fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.set_title(f'Allemagne, test : corrélation {fr(r, 2)}', loc='left', fontsize=9)
    ax.grid(False)
    save(fig, 'residuelle.png')


ROLES = [('Combinaison à trois', 'Modèle final (LEAR + LightGBM + DNN)', 'final'),
         ('Combinaison finale (paire)', 'Paire LEAR + 1 modèle', 'model'),
         ('DNN du trio', 'DNN', 'model'), ("Modèle d'arbres du trio", 'LightGBM', 'model'),
         ('LEAR final', 'LEAR + données retenues', 'model'), ('LEAR de base', 'LEAR de base', 'base'),
         ('Régression AR horaire (364 j)', 'Régression AR horaire', 'naive'), ('Naïf J-1', 'J-1', 'naive'),
         ('Moyenne (J-1, J-7)', 'Moyenne (J-1, J-7)', 'naive'), ('Moyenne des 7 derniers jours', 'Moyenne 7 jours', 'naive'),
         ('Médiane J-7, J-14, J-21, J-28', 'Médiane J-7…J-28', 'naive'),
         ('Naïf article (J-7 lun/sam/dim, J-1 sinon)', "Naïf de l'article", 'naive'),
         ('J-7 + dérive du niveau (J-1 - J-8)', 'J-7 + dérive', 'naive'), ('J-7 x évolution du gaz TTF', 'J-7 × gaz TTF', 'naive'),
         ('Naïf J-7', 'J-7', 'naive')]
KIND = {'final': AMBER, 'model': NAVY, 'base': '#6F7F95', 'naive': GREY}


def mae():
    """MAE de test des modèles et des 9 naïfs, par pays."""
    t = pd.read_csv(os.path.join(OUT, 'test_roles.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True)
    for ax, m in zip(axes, MK):
        s = t[(t.market == m) & (t.end == END)].set_index('role').MAE
        vals = [s[r] for r, _, _ in ROLES]
        ys = np.arange(len(ROLES))[::-1]
        ax.barh(ys, vals, color=[KIND[k] for _, _, k in ROLES], height=0.68)
        for y, v, (_, _, k) in zip(ys, vals, ROLES):
            ax.text(v + 0.5, y, fr(v), va='center', fontsize=9, color=INK, fontweight='bold' if k == 'final' else 'normal')
        ax.set_yticks(ys, [lab for _, lab, _ in ROLES], fontsize=9)
        ax.set_title(MK[m], loc='left', color=COL[m])
        ax.set_xlabel('MAE de test (€/MWh), plus bas = meilleur')
        ax.set_xlim(0, 44)
        ax.grid(axis='y', visible=False)
        ax.axhline(ys[6] + 0.5, color=MUTED, lw=0.8, ls=':')
    fig.tight_layout()
    save(fig, 'mae_test.png')


def sources():
    """Gain de MAE de validation de chaque source ajoutée seule (LEAR), et retenue ou non."""
    tabs, kept = {}, {}
    name = lambda g: f'lear+{g}' if g == 'neighbors+the+eua' else f'lear+all+{g}'
    for m in MK:
        t = pd.read_csv(os.path.join(OUT, f'val_lear_{m}_{END}.csv'), index_col=0)
        c = json.load(open(os.path.join(OUT, f'choices_{m}_{END}.json'), encoding='utf-8'))
        tabs[m] = {k: t.gain_pct.get(name(k), np.nan) for k in NAMES if name(k) in t.index}
        kept[m] = set(c['kept']) | ({c['swap']} if c['swap'] else set())
    g = pd.DataFrame(tabs)
    g = g.loc[g.mean(axis=1).sort_values().index]
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 5.5), sharey=True)
    ys = np.arange(len(g))
    for ax, m in zip(axes, MK):
        cols = [COL[m] if k in kept[m] else GREY for k in g.index]
        ax.barh(ys, g[m].values, color=cols, height=0.7)
        for y, v, k in zip(ys, g[m].values, g.index):
            if k in kept[m]:
                ax.text(max(v, 0) + 0.15, y, fr(v), va='center', fontsize=9, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(MK[m], loc='left', color=COL[m])
        ax.set_xlabel('gain de MAE de validation (%)')
        ax.set_xlim(-2, 9.5)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(ys, [NAMES[k] for k in g.index], fontsize=9)
    fig.tight_layout()
    save(fig, 'sources.png')


def importance():
    """Importance par groupe : LEAR (permutation) et LightGBM (SHAP), 6 premiers groupes par pays."""
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 2.75))
    for ax, m in zip(axes, MK):
        a = pd.read_csv(os.path.join(ROOT, 'results', 'interpret', f'lear_{m}_{END}.csv'), index_col=0)['part_importance_pct']
        b = pd.read_csv(os.path.join(ROOT, 'results', 'interpret', f'gbm_{m}_{END}.csv'), index_col=0)['part_importance_pct']
        d = pd.DataFrame({'LEAR (permutation)': a, 'LightGBM (SHAP)': b}).fillna(0)
        d = d.loc[d.mean(axis=1).sort_values(ascending=False).index[:6]][::-1]
        ys = np.arange(len(d))
        ax.barh(ys + 0.19, d.iloc[:, 0], height=0.36, color=COL[m], label=d.columns[0])
        ax.barh(ys - 0.19, d.iloc[:, 1], height=0.36, color=COL[m], alpha=0.4, label=d.columns[1])
        ax.set_yticks(ys, [SHORT(k) for k in d.index], fontsize=10)
        ax.set_title(MK[m], loc='left', color=COL[m])
        ax.set_xlabel("part de l'importance (%)")
        ax.grid(axis='y', visible=False)
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    from matplotlib.patches import Patch
    fig.legend([Patch(color=MUTED), Patch(color=MUTED, alpha=0.4)], ['barre foncée : LEAR (permutation)', 'barre claire : LightGBM (SHAP)'],
               loc='upper right', ncol=2, fontsize=9.5)
    save(fig, 'importance.png')


def semaine(market='DE_recent'):
    """Semaine du test avec le prix le plus bas : prix réels et prévus la veille."""
    import protocol as P
    df = load(market)
    real, idx = df['Price'].values[-(P.VAL + P.TEST):], df.index[-(P.VAL + P.TEST):]
    ch = json.load(open(os.path.join(OUT, f'choices_{market}_{END}.json'), encoding='utf-8'))
    s = lambda mod: P.series(market, END, mod, ch['clip'], 'all')
    c = ch['trio_combo']
    base, final = s('lear'), P.combo_n(real, [s(x) for x in c['models']], c['window'])
    test = pd.Series(real[P.VAL:], index=idx[P.VAL:])
    day = test.idxmin().normalize()
    a = day - pd.Timedelta(days=day.dayofweek)
    w = (idx >= a) & (idx < a + pd.Timedelta(days=7))
    loc = idx[w].tz_localize('UTC').tz_convert('Europe/Paris').tz_localize(None)
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(loc, real[w], color=INK, lw=2.2, label='prix réel')
    ax.plot(loc, base[w], color=GREY, lw=1.6, ls='--', label=f'LEAR de base (MAE {fr(np.abs(base[w] - real[w]).mean())})')
    ax.plot(loc, final[w], color=AMBER, lw=2.2, label=f'modèle final (MAE {fr(np.abs(final[w] - real[w]).mean())})')
    i = int(np.argmin(real[w]))
    ax.annotate(f'1er mai, 13h : {fr(real[w][i], 0)} €/MWh\n(férié + solaire)', xy=(loc[i], real[w][i]),
                xytext=(loc[i] - pd.Timedelta(hours=62), real[w][i] + 40), fontsize=10, color=INK, ha='right',
                arrowprops=dict(arrowstyle='->', color=INK, lw=1))
    ax.set_ylabel('€/MWh')
    ax.xaxis.set_major_locator(mdates.DayLocator())
    jours = ['lun.', 'mar.', 'mer.', 'jeu.', 'ven.', 'sam.', 'dim.']
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{jours[mdates.num2date(v).weekday()]} {mdates.num2date(v):%d/%m}"))
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    save(fig, 'semaine.png')


BAT = [('Combinaison à trois', 'Modèle final', 'final'), ('LEAR final', 'LEAR + données retenues', 'model'),
       ('LEAR de base', 'LEAR de base', 'base')]


def batterie():
    """Batterie 4 h, 1 cycle par jour : part du gain avec prévision parfaite, naïfs compris."""
    t = pd.read_csv(os.path.join(OUT, 'test_batterie_4h.csv'))
    t = t[t.cycles == 1]
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 2.95), sharey=True)
    de = t[t.market == 'DE_recent'].set_index('role').pct_parfait
    lab = dict((x, l) for x, l, _ in ROLES)
    nav = [r for r, _, k in ROLES if k == 'naive']
    rows = [(r, l, k) for r, l, k in BAT] + [(r, lab[r], 'naive') for r in sorted(nav, key=lambda r: -de[r])]
    ys = np.arange(len(rows))[::-1]
    for ax, m in zip(axes, MK):
        s = t[t.market == m].set_index('role').pct_parfait
        v = [s[r] for r, _, _ in rows]
        ax.barh(ys, v, color=[KIND[k] for _, _, k in rows], height=0.68)
        for y, x, (_, _, k) in zip(ys, v, rows):
            ax.text(x + 0.15, y, fr(x), va='center', fontsize=8.5, color=INK, fontweight='bold' if k == 'final' else 'normal')
        ax.set_xlim(80, 100.5)
        ax.set_title(MK[m], loc='left', color=COL[m])
        ax.set_xlabel('% du gain avec prévision parfaite')
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(ys, [l for _, l, _ in rows], fontsize=9)
    fig.tight_layout()
    save(fig, 'batterie.png')


def merit():
    """Schéma du merit order (valeurs illustratives) : le prix est le coût de la dernière centrale appelée."""
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    blocs = [('Éolien,\nsolaire', 34, 2, '#8CCB9B'), ('Nucléaire,\nhydraulique', 22, 12, '#9DB7E0'),
             ('Lignite', 10, 48, '#A7AFBC'), ('Charbon', 9, 72, '#7E8898'), ('Gaz', 20, 112, '#F5C451'),
             ('Pointe', 7, 210, FR)]
    x, ticks, labs = 0, [], []
    for nom, w, c, col in blocs:
        ax.bar(x, max(c, 5), width=w, align='edge', color=col, edgecolor='white', lw=1.5)
        ticks.append(x + w / 2)
        labs.append(nom)
        x += w
    for d, lab, p, col, ha in ((45, 'Demande faible\n(midi ensoleillé)', 12, DE, 'left'),
                               (88, "Demande forte\n(soir d'hiver)", 112, NAVY, 'right')):
        ax.axvline(d, color=col, lw=1.6, ls='--')
        ax.text(d + (0.8 if ha == 'left' else -0.8), 248, lab, color=col, fontsize=9, va='top', ha=ha, fontweight='bold')
        ax.plot([0, d], [p, p], color=col, lw=1, ls=':')
        ax.scatter([d], [p], s=55, color=col, zorder=5, edgecolor='white', lw=1.2)
        ax.text(1, p + 4, f'prix ≈ {p} €/MWh', color=col, fontsize=9, va='bottom', fontweight='bold')
    ax.set_xlim(0, x)
    ax.set_ylim(0, 250)
    ax.set_xticks(ticks, labs, fontsize=8.5)
    ax.grid(axis='x', visible=False)
    ax.set_xlabel('Centrales classées de la moins chère à la plus chère (valeurs illustratives)', fontsize=9.5)
    ax.set_ylabel('Coût de production (€/MWh)', fontsize=9.5)
    fig.tight_layout()
    save(fig, 'merit.png')


if __name__ == '__main__':
    for f in (merit, prix, profils, residuelle, mae, sources, importance, semaine, batterie):
        f()
        print('ok', f.__name__, flush=True)
