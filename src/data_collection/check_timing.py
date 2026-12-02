"""Contrôle automatique : la prévision du jour J n'utilise que des informations publiées avant l'enchère de J-1 (12h, heure
de Paris ; seuil retenu ici : J-1 à 10h UTC, plus strict, sauf prix suisse et enchère de CO2, connus à 11h10 au plus tard). Pour chaque jour J testé, toutes les données publiées APRÈS ce
seuil (selon l'heure de publication de chaque source) sont remplacées par du bruit ; les variables du jour J, la cible
d'apprentissage et la prévision LEAR doivent rester identiques au bit près.
Vérifie aussi que l'apprentissage et les combinaisons n'utilisent que les jours jusqu'à J-2 (check_training).
Usage : python src/data_collection/check_timing.py [marché ...]   (par défaut DE_recent FR_recent)"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
import epf

PARIS = 'Europe/Paris'
CUT = pd.Timedelta(hours=14)   # J - 14 h = J-1 à 10h UTC


def local_date(ix):
    """Date locale (Paris) de chaque horodatage UTC."""
    return pd.DatetimeIndex(ix).tz_localize('UTC').tz_convert(PARIS).tz_localize(None).normalize()


# Heure de publication de chaque ligne, par source : fonction (index, J) -> masque des lignes publiées après le seuil.
# h = horodatage UTC horaire ; d = date journalière (jour local).
auction = lambda h, J: local_date(h) >= J                      # prix d'enchère day-ahead du jour local L : connu en L-1 vers 13h
dayahead_info = lambda h, J: local_date(h) >= J + pd.Timedelta(days=1)   # publié en L-1 avant midi (prévisions, flow-based, réserves...)
realized = lambda h, J: h >= J - CUT                           # mesure réalisée : connue après l'heure
close = lambda d, J: d >= J - pd.Timedelta(days=1)             # clôture du jour d : après 12h
RULES = {
    'neighbors_recent.csv': auction, 'ec/price_dayahead.csv': dayahead_info,   # prix suisse de J : enchère à 11h en J-1
    'intraday_DE_recent.csv': realized, 'flows_DE_recent.csv': realized,
    'fuels.csv': close, 'fuels_extra.csv': close,
    'ec/available_de.csv': lambda h, J: local_date(h + pd.Timedelta(hours=3)) >= J - pd.Timedelta(days=1),
    'ec/spot_fr.csv': realized, 'ec/filling_level.csv': lambda d, J: d >= J - pd.Timedelta(days=13),
    'other/gb_imrp.csv': dayahead_info, 'other/reserves.csv': dayahead_info,
    'other/agsi.csv': lambda d, J: d >= J - pd.Timedelta(days=2),          # jour gazier d publié à 19h30 en d+1
    'other/eua_auction.csv': lambda d, J: d >= J,                          # enchère du jour d : résultat à 11h en d
    'other/tempo.csv': lambda d, J: d >= J + pd.Timedelta(days=1),         # couleur de d publiée à 10h30 en d-1
    'other/rivers.csv': lambda d, J: d >= J - pd.Timedelta(days=1),
    'jao/maxnetpos_core.csv': dayahead_info, 'jao/maxbex_core.csv': dayahead_info,
}
FORECAST_COLS = ('fc_',)   # data/ec/country_xx.csv : colonnes de prévision (publiées en J-1) ; les autres sont réalisées


def rule(name):
    if name.startswith('ec/country_') or name == 'ec/spot_de.csv':
        return None   # traité colonne par colonne
    if name.startswith('entsoe/fc_'):
        return dayahead_info
    if name.startswith('entsoe/outages_') or name == 'other/school.csv':
        return 'asof'   # déjà construit « tel que connu en J-1 à 10h UTC » (build_entsoe.py) ou connu à l'avance
    return RULES[name]


def perturb(f, name, J, rng):
    f = f.copy()
    num = f.select_dtypes('number').columns
    f[num] = f[num].astype(float)
    if name == 'ec/spot_de.csv':   # gaz THE : valeur du jour de livraison local (négocié la veille) ; CO2 : résultat d'enchère, horodaté à sa publication
        for c in num:
            m = (lambda h, J: local_date(h) >= J)(f.index, J) if c.startswith('Gas') else realized(f.index, J)
            f.loc[m, c] = rng.normal(1e4, 1e3, m.sum())
        return f
    if name.startswith('ec/country_'):
        for c in num:
            m = (dayahead_info if c.startswith(FORECAST_COLS) else realized)(f.index, J)
            f.loc[m, c] = rng.normal(1e4, 1e3, m.sum())
        return f
    r = rule(name)
    if r == 'asof':
        return f
    m = np.asarray(r(f.index, J))
    f.loc[m, num] = rng.normal(1e4, 1e3, (m.sum(), len(num)))
    return f


def check(market, J, groups):
    rng = np.random.default_rng(0)
    real_csv, real_load = epf._csv, epf.load
    epf.END = None
    base = real_load(market)

    def noisy_load(mk):
        df = real_load(mk)
        df = df.copy()
        df.loc[auction(df.index, J), 'Price'] = rng.normal(1e4, 1e3, auction(df.index, J).sum())
        m = dayahead_info(df.index, J)
        df.loc[m, ['Exog1', 'Exog2']] = rng.normal(1e4, 1e3, (m.sum(), 2))
        df.attrs = real_load(mk).attrs
        return df

    out = {}
    for tag, csv, load in (('vrai', real_csv, real_load), ('bruit', lambda n: perturb(real_csv(n), n, J, rng), noisy_load)):
        epf._csv, epf.load = csv, load
        try:
            df = load(market)
            days, m = epf.daily(df)
            idx, X, D, Y = epf.features(days, m)
            t = int(np.where(days[idx] == J)[0][0])
            blocks = {'base': X[t]}
            for g in groups:
                blocks[g] = np.asarray(epf.additional(df, days, idx, g, market))[t]
            # apprentissage LEAR (fenêtre courte) : ne doit dépendre que de lignes connues
            pred = epf.lear_raw(X, D, Y, t, 56, epf.gap(market))[0]
            out[tag] = (blocks, pred)
        finally:
            epf._csv, epf.load = real_csv, real_load
    # égalité à l'arrondi près (les sommes groupées de pandas peuvent différer de 1e-12 selon les autres lignes)
    same = lambda a, b: np.allclose(a, b, rtol=1e-9, atol=1e-9)
    bad = [g for g in out['vrai'][0] if not same(out['vrai'][0][g], out['bruit'][0][g])]
    if not same(out['vrai'][1], out['bruit'][1]):
        bad.append('apprentissage LEAR')
    return bad


def check_training():
    """Apprentissage et poids des combinaisons (jours UTC, gap = 1) : avec la ligne J-1 et tout ce qui suit remplacés par
    des valeurs manquantes, chaque modèle doit encore produire une prévision finie pour le jour J."""
    import protocol
    rng = np.random.default_rng(1)
    n, t = 200, 150
    X, D, Y = rng.normal(size=(n, 250)), np.eye(7)[np.arange(n) % 7], rng.normal(50, 10, (n, 24))
    Y[t - 1:] = np.nan
    out = {'lear': epf.lear_raw(X, D, Y, t, 56, gap=1)[0], 'dnn': epf.dnn_block(X, D, Y, t, t + 7, window=100, seeds=1, gap=1)}
    out.update({g: f(X, D, Y, t, t + 7, gap=1) for g, f in epf.NONLINEAR.items() if g != 'dnn'})
    real = np.r_[rng.normal(50, 10, (t - 1) * 24), np.full((n - t + 1) * 24, np.nan)]
    a, b = rng.normal(50, 10, n * 24), rng.normal(50, 10, n * 24)
    out['combinaison'] = protocol.combo(real, a, b, 28).reshape(-1, 24)[t]
    out['combinaison à trois'] = protocol.combo_n(real, [a, b, 0.9 * a], 28).reshape(-1, 24)[t]
    bad = [k for k, v in out.items() if not np.isfinite(v).all()]
    print('Apprentissage :', 'OK' if not bad else f'utilise J-1 ou après : {bad}', flush=True)
    return not bad


if __name__ == '__main__':
    markets = sys.argv[1:] or ['DE_recent', 'FR_recent']
    # jours ordinaires, changements d'heure (et leurs lendemains), débuts de séries, trous connus, fin des données
    days = pd.to_datetime(['2019-03-31', '2019-04-01', '2019-10-27', '2020-01-15', '2020-07-15', '2020-07-31', '2020-12-31',
                           '2021-01-20', '2021-03-28', '2021-10-31', '2021-11-01', '2022-03-27', '2022-06-09', '2022-08-25',
                           '2022-10-30', '2023-01-10', '2023-03-26', '2024-03-31', '2024-06-20', '2024-10-27', '2025-03-30',
                           '2025-10-01', '2025-10-26', '2026-02-10', '2026-03-29', '2026-07-01', '2026-10-25', '2026-10-29'])
    ok = check_training()
    for mk in markets:
        for J in days:
            bad = check(mk, J, list(epf.GROUPS))
            print(mk, J.date(), 'OK' if not bad else f'INFORMATION POSTÉRIEURE : {bad}', flush=True)
            ok &= not bad
    print('Aucune information postérieure au seuil.' if ok else 'ÉCHEC', flush=True)
