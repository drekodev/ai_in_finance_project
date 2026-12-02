"""Reproduction du benchmark epftoolbox (Lago et al., 2021) + modèles d'amélioration.

Usage : python src/modeling/epf.py <modele> <marche> [fin_test]   modele in {lear, learx, lgbm, dnn, lear+<groupes>, dnn+<groupes>}
(groupes séparés par '+', voir GROUPS ; 'fuels' = ttf+krbn, 'all' = ttf+krbn+neighbors)
<marche> = NP, PJM, FR, BE, DE (epftoolbox) ou DE_recent, FR_recent (energy-charts) ;
fin_test (AAAA-MM-JJ, optionnel) : dernier jour de la période de test (les données postérieures sont ignorées).
Les prévisions sont écrites dans results/<marche>_<modele>.csv (index = date-heure du jour prévu).
"""
import sys
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import median_abs_deviation
from sklearn.linear_model import LassoLarsIC, Lasso

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
TEST_DAYS = 728            # 104 semaines, comme dans epftoolbox
VAL_DAYS = 364             # validation : les 364 jours qui précèdent le test (partie 3)
CLIPS = {'c0.5': 0.5, 'c1': 1.0, 'c2': 2.0, 'cinf': np.inf}   # marges candidates du garde-fou, choisies en validation
WINDOWS = [int(w) for w in os.environ.get('LEAR_WINDOWS', '56,84,1092,1456').split(',')]
NEIGHBOR = {'FR': 'BE', 'BE': 'FR'}   # seuls marchés de la base sur la même période


END = None   # fin de la période de test, fixée par la ligne de commande


def load(market):
    df = pd.read_csv(os.path.join(ROOT, 'data', f'{market}.csv'), index_col=0, parse_dates=True)
    df.columns = ['Price', 'Exog1', 'Exog2']
    if market.endswith('_recent'):
        df = df.loc[START_RECENT:]
        full = pd.date_range(df.index[0], df.index[-1], freq='h')
        if len(full) > len(df):
            # FR : 10 jours incomplets depuis START_RECENT (11 depuis 2018) supprimés au téléchargement, alors que les retards J-k sont comptés en lignes.
            # On rétablit le calendrier : prix day-ahead repris de neighbors_recent.csv (même source), prévisions de la veille à la même heure.
            df = df.reindex(full)
            if market == 'FR_recent':
                df['Price'] = df['Price'].fillna(_csv('neighbors_recent.csv')['FR'])
            for _ in range(2):   # prévisions manquantes : même heure la veille (jamais de valeur postérieure)
                df[['Exog1', 'Exog2']] = df[['Exog1', 'Exog2']].fillna(df[['Exog1', 'Exog2']].shift(24))
    if END is not None:
        df = df.loc[:pd.Timestamp(END) + pd.Timedelta(hours=23)]
    df.attrs['utc'] = market.endswith('_recent')   # jours UTC (les jeux de l'article sont en heure locale)
    return df


def daily(df):
    """Passe de l'horaire (N*24) à des matrices journalières (N, 24). Pour les jours UTC, m['late'] marque les heures
    qui appartiennent déjà au jour local suivant (voir known)."""
    days = df.index[::24].normalize()
    m = {c: df[c].values.reshape(-1, 24) for c in df.columns}
    if df.attrs.get('utc'):
        m['late'] = late_hours(days)
    return days, m


def late_hours(days):
    """(N, 24) : vrai pour les heures UTC du jour d qui appartiennent au jour local (Paris/Berlin) d+1
    (23h UTC l'hiver, 22h et 23h UTC l'été)."""
    t = pd.DatetimeIndex(days).repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(days)), unit='h')
    local = t.tz_localize('UTC').tz_convert('Europe/Paris').tz_localize(None).normalize()
    return np.asarray(local > t.normalize()).reshape(-1, 24)


def gap(market):
    """Jours UTC : la dernière ligne avant le jour prévu (J-1) contient 1 ou 2 heures du jour local J, dont le prix sort de
    l'enchère qu'on prévoit. L'apprentissage (modèles, poids des combinaisons) s'arrête donc à J-2 : gap = 1.
    Les jeux de l'article sont en heure locale : gap = 0."""
    return 1 if market.endswith('_recent') else 0


def known(A, late):
    """Ce qui est connu avant l'enchère de J-1 (12h, heure locale) avec des jours UTC. Les heures « tardives » d'une ligne
    appartiennent au jour local suivant : pour le prix de J-1, elles font partie de l'enchère qu'on prévoit ; pour une
    prévision de J, elles ne sont publiées qu'en J. On les remplace par la même heure de la ligne précédente
    (valeur 24 h plus tôt, déjà connue). À utiliser pour les prix de J-1 et les données publiées en J-1 pour J."""
    out = A.copy()
    out[1:][late[1:]] = A[:-1][late[1:]]
    return out


def features(days, m, extra=None):
    """Variables explicatives du LEAR : prix J-1,J-2,J-3,J-7 ; exogènes J,J-1,J-7 ; jour de semaine.
    `extra` : matrices journalières d'un marché voisin (prix laggés)."""
    P, E1, E2 = m['Price'], m['Exog1'], m['Exog2']
    n = len(days)
    idx = np.arange(7, n)
    # jours UTC : prix de J-1 et prévisions de J limités à ce qui est connu avant l'enchère (voir known)
    K = (lambda A: known(A, m['late'])) if 'late' in m else (lambda A: A)
    lagged = lambda A, k: (K(A) if k == 1 else A)[idx - k]
    blocks = [lagged(P, k) for k in (1, 2, 3, 7)]
    blocks += [(K(E) if k == 0 else E)[idx - k] for E in (E1, E2) for k in (0, 1, 7)]
    if extra is not None:
        # Prix laggés du voisin uniquement : dans epftoolbox, FR et BE partagent les mêmes exogènes
        # (prévisions françaises), les ajouter créerait des colonnes dupliquées qui font échouer LARS.
        blocks += [lagged(extra['Price'], k) for k in (1, 2, 3, 7)]
    X = np.hstack(blocks)
    dow = np.eye(7)[days[idx].dayofweek]
    return idx, X, dow, P[idx]


class Invariant:
    """Transformation 'invariant' d'epftoolbox : normalisation médiane/MAD puis arcsinh."""
    def fit(self, a):
        self.med = np.median(a, axis=0)
        self.mad = median_abs_deviation(a, axis=0, scale='normal')
        self.mad[self.mad < 1e-6] = 1.0
        return self

    def transform(self, a):
        return np.arcsinh((a - self.med) / self.mad)

    def inverse(self, a):
        return np.sinh(a) * self.mad + self.med


def lear_day(X, D, Y, t, window, clip=1.0, gap=0):
    """Recalibre 24 LASSO (un par heure) sur `window` jours précédant t (en sautant les `gap` derniers), prédit le jour t.
    clip : marge du garde-fou (voir lear_raw), np.inf pour le désactiver."""
    out, lo, hi, sy = lear_raw(X, D, Y, t, window, gap)
    return bound(out, lo, hi, sy, clip)


def bound(out, lo, hi, sy, clip):
    """Garde-fou : avec n << p (fenêtre de 56 j), le LASSO peut extrapoler très loin et sinh() exploser.
    La prévision transformée est bornée à l'étendue observée en apprentissage ± clip."""
    return sy.inverse(np.clip(out, lo - clip, hi + clip)[None, :])[0]


def lear_raw(X, D, Y, t, window, gap=0):
    """Prévision LEAR transformée (avant garde-fou), bornes d'apprentissage et transformation de Y.
    Apprentissage sur les `window` jours qui finissent à t-1-gap (voir gap)."""
    s = slice(max(0, t - gap - window), t - gap)
    sx, sy = Invariant().fit(X[s]), Invariant().fit(Y[s])
    Xtr = np.hstack([sx.transform(X[s]), D[s]])
    Ytr = sy.transform(Y[s])
    xt = np.hstack([sx.transform(X[t:t + 1]), D[t:t + 1]])
    out = np.empty(24)
    for h in range(24):
        # LARS donne directement le chemin LASSO exact : on prédit avec le alpha choisi par AIC
        # (équivalent au ré-estimation Lasso(alpha) d'epftoolbox, sans la descente de coordonnées).
        nv = None if len(Ytr) > Xtr.shape[1] + 10 else np.var(Ytr[:, h]) * 0.1
        try:
            mdl = LassoLarsIC(criterion='aic', max_iter=2500, noise_variance=nv).fit(Xtr, Ytr[:, h])
        except ValueError:
            # LARS dégénéré (colonnes quasi colinéaires, n << p) : léger bruit puis nouvel essai
            jit = Xtr + np.random.default_rng(h).normal(0, 1e-6, Xtr.shape)
            mdl = LassoLarsIC(criterion='aic', max_iter=2500, noise_variance=nv).fit(jit, Ytr[:, h])
        out[h] = mdl.predict(xt)[0]
    return out, Ytr.min(0), Ytr.max(0), sy


# Groupes de données supplémentaires (données récentes) et décalage choisi pour être connu avant l'enchère de J-1 à 12h.
# Jours en UTC ; une série journalière datée d est la valeur du jour local d.
GROUPS = {
    'ttf': 'gaz TTF (TTF=F), clôture J-2',
    'krbn': 'carbone, proxy ETF KRBN, clôture J-2',
    'neighbors': 'prix day-ahead J-1 des zones voisines (24 h chacune)',
    'coal': 'charbon API2 (MTF=F), clôture J-2, dernière valeur prolongée après le 26/12/2025',
    'brent': 'Brent (BZ=F), clôture J-2',
    'intraday': 'intraday allemand ID3 (24 h) de J-2',
    'eua': 'CO2, enchère EUA (EU) du jour J-2',
    'the': 'gaz THE spot livré en J-1, donc négocié en J-2',
    'avail': 'puissance disponible DE lignite, houille, gaz de J-2',
    'nuke': 'production nucléaire française réalisée de J-2 (moyenne journalière)',
    'hydro': 'remplissage des réservoirs FR (hebdo) et DE, dernière valeur datée de J-14 au plus tard',
    'flows': 'échanges commerciaux et flux physiques nets de l\'Allemagne (24 h chacun) de J-2',
    'calendar': 'jours fériés nationaux (J, J-1, J-7), fériés régionaux DE, ponts et période de Noël de J : connus à l\'avance',
    'fc_neighbors': 'prévisions day-ahead de J (charge, éolien, solaire, 24 h chacune) de 3 voisins, même convention que Exog1/Exog2',
    'split_res': 'prévision day-ahead de l\'éolien (terrestre + en mer) de J, séparée du solaire (Exog2 = somme des deux)',
    # Sources ENTSO-E, JAO et autres
    'outages': 'puissance indisponible des centrales de J (nucléaire, lignite, charbon, gaz, hydraulique, autres ; '
               '+ nucléaire français pour l\'Allemagne), telle qu\'annoncée en J-1 à 10h UTC',
    'fc_neighbors2': 'prévisions day-ahead de J (charge, éolien, solaire, 24 h chacune), sommées sur les voisins supplémentaires (ENTSO-E)',
    'outages_tx': 'indisponibilités des lignes entre zones actives en J, par frontière, telles qu\'annoncées en J-1 à 10h UTC',
    'outages_nb': 'puissance indisponible des centrales de 3 voisins en J (nucléaire, fossile), telle qu\'annoncée en J-1 à 10h UTC',
    'flowbased': 'domaine flow-based Core de J publié à 10h30 en J-1 (JAO) : net positions min/max de la zone et Maxbex sommés '
                 '(import et export maximaux vers les voisins Core), 24 h chacun ; 0 avant le 08/06/2022, plus un indicateur 0/1',
    'ch_price': 'prix day-ahead suisse de J (enchère vers 11h10, avant la nôtre), 24 h ; les heures 22-23h UTC, qui appartiennent '
                'au jour de livraison suisse J+1, prennent la valeur 24 h plus tôt',
    'gb_price': 'prix day-ahead britannique de J (IMRP, enchères N2EX + EPEX GB à 9h20 heure de Londres), 24 h, même règle '
                'pour les heures du jour de livraison J+1 ; avant le 02/01/2021 (enchère couplée à la nôtre) : prix de J-1, '
                'plus un indicateur 0/1 du régime découplé',
    'school': 'part de la population en vacances scolaires en J, Allemagne et France',
    'tso_err': 'erreurs des prévisions day-ahead des GRT au jour J-2 (moyenne de réalisé - prévu : charge, éolien, solaire), '
               'pays du marché',
    'agsi': 'stocks de gaz AGSI au jour gazier J-3 (remplissage en %, soutirage net en GWh/j ; Allemagne, France, UE)',
    'reserves': 'prix des réserves d\'équilibrage de J (regelleistung.net, enchères clôturées à 8h et 9h en J-1) : aFRR à la hausse '
                'et à la baisse (Allemagne) et FCR de la zone, 24 h chacun',
    'eua_auction': 'prix de la dernière enchère primaire de quotas CO2 (EEX, résultat à 11h) de date <= J-1, et son âge en jours',
    'tempo': 'couleur Tempo de J (RTE, publiée à 10h30 en J-1) : jour blanc, jour rouge',
    'rivers': 'débits moyens de J-2 (Rhône, Loire, Garonne, Moselle, Meuse, Rhin ; Hub-Eau, valeurs validées après coup)',
}
CORE_NEIGHBORS = {'DE': ['AT', 'BE', 'CZ', 'FR', 'NL', 'PL'], 'FR': ['BE', 'DE']}   # frontières physiques dans la région Core
OUTAGE_NEIGHBORS = {'DE': ['BE', 'CH', 'NL'], 'FR': ['BE', 'CH', 'ES']}
FC_NEIGHBORS = {'DE': ['fr', 'nl', 'be'], 'FR': ['de', 'be', 'es']}
FC_EXTRA = {'DE': ['AT', 'CH', 'PL', 'CZ', 'DK1'], 'FR': ['CH', 'ITN']}   # voisins supplémentaires (ENTSO-E, src/data_collection/download_entsoe.py)
ALIASES = {'fuels': ['ttf', 'krbn'], 'all': ['ttf', 'krbn', 'neighbors']}
START_RECENT = '2018-10-01'   # début de la zone DE-LU : même historique pour tous les marchés récents


def groups(extra_data):
    """'all+coal' -> ['ttf', 'krbn', 'neighbors', 'coal'] (ordre conservé, sans doublon)."""
    out = []
    for g in extra_data.split('+'):
        for a in ALIASES.get(g, [g]):
            if a not in GROUPS:
                raise ValueError(a)
            if a not in out:
                out.append(a)
    return out


def _csv(name):
    f = pd.read_csv(os.path.join(ROOT, 'data', name), index_col=0, parse_dates=True)
    if getattr(f.index, 'tz', None) is not None:   # fichiers ENTSO-E datés en UTC explicite
        f.index = f.index.tz_localize(None)
    return f


def _local_daily(s):
    """Série horaire UTC des graphiques energy-charts -> journalière par date locale (valeur du jour à 00h locale = 22-23h UTC)."""
    return s.groupby((s.index + pd.Timedelta(hours=3)).normalize()).mean()


def _daily_lag(f, days, idx, lag):
    """Valeurs journalières (DataFrame) au jour J-lag pour chaque jour prévu, dernière valeur connue prolongée."""
    # dernière valeur connue prolongée ; 0 avant le début de la série (jamais de valeur postérieure)
    f = f.reindex(pd.date_range(min(f.index[0], days[0]), days[-1])).ffill().fillna(0)
    return f.reindex(days[idx] - pd.Timedelta(days=lag)).values


def _hourly_lag(h, df, idx, lag):
    """Profils horaires (24 valeurs par colonne) du jour J-lag. Jours UTC : pour J-1 (prix) et J (prévisions publiées en
    J-1), seules les heures connues avant l'enchère (voir known)."""
    h = h.reindex(df.index).ffill().fillna(0)   # trous : dernière valeur connue ; 0 avant le début de la série
    late = late_hours(df.index[::24]) if df.attrs.get('utc') and lag in (0, 1) else None
    return [(known(a, late) if late is not None else a)[idx - lag] for a in (h[c].values.reshape(-1, 24) for c in h.columns)]


def _easter(y):
    """Dimanche de Pâques (algorithme grégorien anonyme)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    return pd.Timestamp(y, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)


def holidays(country, years):
    """Jours fériés nationaux, et régionaux pour l'Allemagne (Fête-Dieu, Toussaint, Épiphanie : BW, BY, NW...)."""
    nat, reg = [], []
    for y in years:
        e = _easter(y)
        if country == 'FR':
            nat += [f'{y}-01-01', f'{y}-05-01', f'{y}-05-08', f'{y}-07-14', f'{y}-08-15', f'{y}-11-01', f'{y}-11-11', f'{y}-12-25']
            nat += [e + pd.Timedelta(days=k) for k in (1, 39, 50)]   # lundi de Pâques, Ascension, lundi de Pentecôte
        else:
            nat += [f'{y}-01-01', f'{y}-05-01', f'{y}-10-03', f'{y}-12-25', f'{y}-12-26']
            nat += [e + pd.Timedelta(days=k) for k in (-2, 1, 39, 50)]   # Vendredi saint, lundi de Pâques, Ascension, Pentecôte
            reg += [f'{y}-01-06', f'{y}-11-01', e + pd.Timedelta(days=60)]
    return pd.DatetimeIndex(nat), pd.DatetimeIndex(reg)


def calendar(days, country):
    """Indicateurs journaliers : férié national (J, J-1, J-7), férié régional, pont (lundi ou vendredi collé à un férié), Noël (24/12-31/12)."""
    nat, reg = holidays(country, range(days[0].year - 1, days[-1].year + 2))
    hol = days.isin(nat)
    near = days.isin(nat + pd.Timedelta(days=1)) & (days.dayofweek == 4) | days.isin(nat - pd.Timedelta(days=1)) & (days.dayofweek == 0)
    xmas = (days.month == 12) & (days.day >= 24) & ~hol
    lag = lambda a, k: np.r_[np.zeros(k, bool), a[:-k]]
    return np.column_stack([hol, lag(hol, 1), lag(hol, 7), days.isin(reg), near & ~hol, xmas]).astype(float)


def _forecasts(cc):
    """Prévisions day-ahead (charge, éolien terrestre + en mer, solaire) d'un pays, horaires UTC (data/ec/country_<cc>.csv)."""
    f = _csv(f'ec/country_{cc}.csv')
    wind = f['fc_wind_onshore_da'].add(f.get('fc_wind_offshore_da', 0 * f['fc_wind_onshore_da']), fill_value=0)
    return pd.DataFrame({'load': f['fc_load_da'], 'wind': wind, 'solar': f['fc_solar_da']})


def additional(df, days, idx, which, market='DE_recent'):
    """Données supplémentaires alignées sur les jours prévus `idx` (voir GROUPS pour les décalages)."""
    blocks = []
    for g in groups(which):
        if g in ('ttf', 'krbn'):
            blocks.append(_daily_lag(_csv('fuels.csv')[[{'ttf': 'TTF', 'krbn': 'CO2'}[g]]], days, idx, 2))
        elif g in ('coal', 'brent'):
            blocks.append(_daily_lag(_csv('fuels_extra.csv')[[{'coal': 'Coal_API2', 'brent': 'Brent'}[g]]], days, idx, 2))
        elif g == 'neighbors':
            nb = _csv('neighbors_recent.csv')
            if market.startswith('FR'):   # pour la France : l'Allemagne remplace la France dans la liste des voisins
                nb = nb.drop(columns='FR').assign(DE=load('DE_recent')['Price'])
            blocks += _hourly_lag(nb, df, idx, 1)
        elif g == 'intraday':
            blocks += _hourly_lag(_csv('intraday_DE_recent.csv')[['Intraday Continuous ID3-Price (DE-LU)']], df, idx, 2)
        elif g == 'eua':
            blocks.append(_daily_lag(_local_daily(_csv('ec/spot_de.csv')['CO2 Emission Allowances, Auction EU']).to_frame(), days, idx, 2))
        elif g == 'the':
            # THE (spot, daté du jour de livraison) commence le 03/01/2020 : complété par le TTF avant (mêmes unités, €/MWh)
            the = _local_daily(_csv('ec/spot_de.csv')['Gas (NCG, THE)'])
            ttf = _csv('fuels.csv')['TTF'].shift(1, freq='D')   # TTF clôturé en d-1 ≈ THE livré en d
            blocks.append(_daily_lag(the.combine_first(ttf).to_frame(), days, idx, 1))
        elif g == 'avail':
            av = _local_daily(_csv('ec/available_de.csv'))
            av = av[[c for c in av.columns if c.split(' ')[0] in ('Lignite', 'Hard', 'Natural') and 'Available' in c]]
            blocks.append(_daily_lag(av, days, idx, 2))
        elif g == 'nuke':
            nuc = _csv('ec/spot_fr.csv')['Nuclear'].reindex(df.index).ffill().fillna(0)
            blocks.append(nuc.values.reshape(-1, 24).mean(1)[idx - 2, None])
        elif g == 'hydro':
            fl = _csv('ec/filling_level.csv')[['fr_France', 'de_Germany']]
            blocks.append(_daily_lag(fl, days, idx, 14))
        elif g == 'flows':
            blocks += _hourly_lag(_csv('flows_DE_recent.csv')[['cbet_sum', 'cbpf_sum']], df, idx, 2)
        elif g == 'calendar':
            blocks.append(calendar(days, market[:2])[idx])
        elif g == 'fc_neighbors':
            for cc in FC_NEIGHBORS[market[:2]]:
                blocks += _hourly_lag(_forecasts(cc), df, idx, 0)
        elif g == 'split_res':
            blocks += _hourly_lag(_forecasts(market[:2].lower())[['wind']], df, idx, 0)
        elif g == 'outages':   # déjà calculé « tel que connu en J-1 à 10h UTC » (src/data_collection/build_entsoe.py) : valeur du jour J
            o = _csv(f'entsoe/outages_gen_{market[:2]}.csv')
            if market.startswith('DE'):
                o = o.assign(fr_nuclear=_csv('entsoe/outages_gen_FR.csv')['nuclear'])
            blocks.append(_daily_lag(o, days, idx, 0))
        elif g == 'fc_neighbors2':
            fc = [_csv(f'entsoe/fc_{z}.csv') for z in FC_EXTRA[market[:2]]]
            # série non publiée (éolien tchèque) ou pas encore publiée (solaire polonais avant 2020) : comptée 0 dans la somme
            blocks += _hourly_lag(sum(f.reindex(df.index).ffill().fillna(0) for f in fc), df, idx, 0)
        elif g == 'outages_nb':
            for z in OUTAGE_NEIGHBORS[market[:2]]:
                o = _csv(f'entsoe/outages_gen_{z}.csv')
                o = pd.DataFrame({'nuclear': o['nuclear'], 'fossil': o[['lignite', 'coal', 'gas']].sum(axis=1)})
                blocks.append(_daily_lag(o, days, idx, 0))
        elif g == 'flowbased':
            z = market[:2]
            npos, mbx = _csv('jao/maxnetpos_core.csv'), _csv('jao/maxbex_core.csv')
            fb = pd.DataFrame({'min': npos[f'min{z}'], 'max': npos[f'max{z}'],
                               'imp': mbx[[f'border_{n}_{z}' for n in CORE_NEIGHBORS[z]]].sum(axis=1, min_count=1),
                               'exp': mbx[[f'border_{z}_{n}' for n in CORE_NEIGHBORS[z]]].sum(axis=1, min_count=1)})
            on = df.index >= fb.dropna().index[0]   # flow-based en place
            fb = fb.reindex(df.index).ffill()
            fb.loc[~on] = 0.0
            blocks += _hourly_lag(fb, df, idx, 0)
            blocks.append(on.reshape(-1, 24)[idx, :1].astype(float))
        elif g == 'ch_price':
            ch = _csv('ec/price_dayahead.csv')['CH']   # heures du jour de livraison J+1 : retirées par _hourly_lag
            blocks += _hourly_lag(ch[~ch.index.duplicated()].to_frame(), df, idx, 0)
        elif g == 'gb_price':
            gb = _csv('other/gb_imrp.csv')['GB']
            gb = gb[~gb.index.duplicated()].asfreq('h')
            coupled = gb.index < '2021-01-01 23:00'   # livraisons jusqu'au 01/01/2021 (heure de Londres) : enchère couplée
            gb = gb.where(~coupled, gb.shift(24))
            blocks += _hourly_lag(gb.to_frame(), df, idx, 0)
            blocks.append((days[idx] >= pd.Timestamp('2021-01-02')).astype(float)[:, None])
        elif g == 'school':
            blocks.append(_daily_lag(_csv('other/school.csv'), days, idx, 0))
        elif g == 'tso_err':
            c = _csv(f'ec/country_{market[:2].lower()}.csv').resample('h').mean()
            off = (c['gen_Wind_offshore'] - c['fc_wind_offshore_da']).fillna(0) if 'gen_Wind_offshore' in c else 0   # France : éolien en mer depuis 2022
            err = pd.DataFrame({'load': c['gen_Load'] - c['fc_load_da'],
                                'wind': c['gen_Wind_onshore'] - c['fc_wind_onshore_da'] + off,
                                'solar': c['gen_Solar'] - c['fc_solar_da']})
            blocks.append(_daily_lag(err.resample('D').mean(), days, idx, 2))
        elif g == 'agsi':
            blocks.append(_daily_lag(_csv('other/agsi.csv'), days, idx, 3))
        elif g == 'rivers':
            blocks.append(_daily_lag(_csv('other/rivers.csv'), days, idx, 2))
        elif g == 'reserves':   # heures UTC de la tranche du jour local J+1 retirées par _hourly_lag ; mFRR exclue (heure non vérifiée)
            r = _csv('other/reserves.csv')
            blocks += _hourly_lag(r[['afrr_pos_DE', 'afrr_neg_DE', f'fcr_{market[:2]}']], df, idx, 0)
        elif g == 'eua_auction':
            a = _csv('other/eua_auction.csv')[['eua_price']]
            a['age'] = 0.0   # jours écoulés depuis l'enchère, une fois la série prolongée aux jours sans enchère
            full = a.reindex(pd.date_range(a.index[0], days[-1]))
            full['age'] = full.groupby(full['eua_price'].notna().cumsum()).cumcount()
            blocks.append(_daily_lag(full.ffill().assign(age=full['age']), days, idx, 1))
        elif g == 'tempo':
            blocks.append(_daily_lag(_csv('other/tempo.csv'), days, idx, 0))
        elif g == 'outages_tx':
            blocks.append(_daily_lag(_csv(f'entsoe/outages_tx_{market[:2]}.csv'), days, idx, 0))
    return np.hstack(blocks)


def prepare_lear(market, extra_data=None, n_days=TEST_DAYS):
    """Matrices du LEAR (avec données ajoutées éventuelles) et indices des n_days derniers jours (validation + test).
    Sert au calcul distribué (Modal) et au DNN."""
    df = load(market)
    days, m = daily(df)
    idx, X, D, Y = features(days, m)
    if extra_data:
        X = np.hstack([X, additional(df, days, idx, extra_data, market)])
    return df, X, D, Y, list(range(len(idx) - n_days, len(idx)))


def run_lear(market, neighbor=False, extra_data=None):
    df = load(market)
    days, m = daily(df)
    extra = None
    if neighbor:
        nb = load(NEIGHBOR[market])
        nb = nb.reindex(df.index).ffill()   # mêmes dates horaires
        extra = daily(nb)[1]
    idx, X, D, Y = features(days, m, extra)
    if extra_data:
        X = np.hstack([X, additional(df, days, idx, extra_data, market)])
    tests = range(len(idx) - TEST_DAYS, len(idx))
    res = {}
    for w in WINDOWS:
        preds = Parallel(n_jobs=-1, batch_size=4)(delayed(lear_day)(X, D, Y, t, w, gap=gap(market)) for t in tests)
        res[f'{w}'] = np.array(preds).ravel()
        print(market, 'window', w, 'done', flush=True)
    out = pd.DataFrame(res, index=df.index[-TEST_DAYS * 24:])
    out['Ensemble'] = out[[str(w) for w in WINDOWS]].mean(axis=1)
    return out


def run_lgbm(market, retrain_every=28, window=1456):
    """Gradient boosting par heure, mêmes variables + fenêtre glissante, recalibré tous les 28 jours."""
    import lightgbm as lgb
    df = load(market)
    days, m = daily(df)
    idx, X, D, Y = features(days, m)
    X = np.hstack([X, D, X[:, :96].reshape(-1, 4, 24).mean(axis=2)])  # + moyennes journalières des lags
    first = len(idx) - TEST_DAYS
    preds = np.empty((TEST_DAYS, 24))
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                  objective='l1', verbose=-1, n_jobs=1)
    for start in range(first, len(idx), retrain_every):
        s = slice(max(0, start - gap(market) - window), start - gap(market))
        stop = min(start + retrain_every, len(idx))
        fit = lambda h: lgb.LGBMRegressor(**params).fit(X[s], Y[s, h]).predict(X[start:stop])
        cols = Parallel(n_jobs=4, prefer='threads')(delayed(fit)(h) for h in range(24))
        preds[start - first:stop - first] = np.column_stack(cols)
        print(market, 'lgbm', start - first, flush=True)
    return pd.DataFrame({'Ensemble': preds.ravel()}, index=df.index[-TEST_DAYS * 24:])


def dnn_fit_predict(Xtr, Ytr, Xte, seed):
    from sklearn.neural_network import MLPRegressor
    mdl = MLPRegressor(hidden_layer_sizes=(256, 128), activation='relu', alpha=1e-3, learning_rate_init=1e-3,
                       batch_size=64, max_iter=300, early_stopping=True, validation_fraction=0.15,
                       n_iter_no_change=20, random_state=seed)
    return mdl.fit(Xtr, Ytr).predict(Xte)


def dnn_block(X, D, Y, start, stop, window=1456, seeds=4, gap=0):
    """Entraîne le MLP sur `window` jours avant `start` (en sautant les `gap` derniers, voir gap) et prédit les jours
    start..stop-1 (ensemble de `seeds` graines)."""
    s = slice(max(0, start - gap - window), start - gap)
    sx, sy = Invariant().fit(X[s]), Invariant().fit(Y[s])
    Xtr = np.hstack([sx.transform(X[s]), D[s]])
    Xte = np.hstack([sx.transform(X[start:stop]), D[start:stop]])
    outs = Parallel(n_jobs=seeds)(delayed(dnn_fit_predict)(Xtr, sy.transform(Y[s]), Xte, k) for k in range(seeds))
    return sy.inverse(np.mean(outs, axis=0))


def _panel(X, D, a, b):
    """Une ligne par (jour, heure) : toutes les variables du jour, jour de semaine, heure, et les 10 variables de base
    (prix J-1, J-2, J-3, J-7, Exog1 et Exog2 de J, J-1, J-7) de la même heure, pour que les arbres les trouvent directement."""
    n = b - a
    base = np.stack([X[a:b, k * 24:(k + 1) * 24] for k in range(10)], axis=2).reshape(n * 24, 10)
    return np.column_stack([np.repeat(X[a:b], 24, 0), np.repeat(D[a:b].argmax(1), 24), np.tile(np.arange(24), n), base])


def gbm_block(X, D, Y, start, stop, window=1456, objective='l1', n_estimators=600, learning_rate=0.05, num_leaves=31,
              min_child_samples=50, colsample_bytree=0.5, gap=0):
    """Gradient boosting (LightGBM) sur `window` jours avant `start`, prévision des jours start..stop-1.
    Un seul modèle pour les 24 heures (format panel, voir _panel) ; cible transformée comme le LEAR (médiane/MAD + arcsinh par heure).
    Les arbres sont insensibles aux transformations monotones des variables : X n'est pas transformé. Graine fixe, calcul déterministe."""
    import lightgbm as lgb
    b = start - gap   # fin de l'apprentissage (voir gap)
    a = max(0, b - window)
    sy = Invariant().fit(Y[a:b])
    mdl = lgb.LGBMRegressor(objective=objective, n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                            min_child_samples=min_child_samples, colsample_bytree=colsample_bytree, subsample=0.8, subsample_freq=1, random_state=0, deterministic=True,
                            force_row_wise=True, n_jobs=8, verbose=-1)
    mdl.fit(_panel(X, D, a, b), sy.transform(Y[a:b]).ravel())
    return sy.inverse(mdl.predict(_panel(X, D, start, stop)).reshape(-1, 24))


def rf_block(X, D, Y, start, stop, window=1456, gap=0):
    """Forêt aléatoire (bagging, LightGBM en mode 'rf') : 300 arbres profonds sur des sous-échantillons de lignes et de
    variables, prévision = moyenne des arbres. Même format panel et même cible que gbm_block."""
    import lightgbm as lgb
    b = start - gap   # fin de l'apprentissage (voir gap)
    a = max(0, b - window)
    sy = Invariant().fit(Y[a:b])
    mdl = lgb.LGBMRegressor(boosting_type='rf', n_estimators=300, num_leaves=255, min_child_samples=20, subsample=0.632,
                            subsample_freq=1, colsample_bytree=0.33, random_state=0, deterministic=True, force_row_wise=True,
                            n_jobs=8, verbose=-1)
    mdl.fit(_panel(X, D, a, b), sy.transform(Y[a:b]).ravel())
    return sy.inverse(mdl.predict(_panel(X, D, start, stop)).reshape(-1, 24))


NONLINEAR = {'dnn': dnn_block, 'gbm': gbm_block, 'gbmsq': lambda *a, **k: gbm_block(*a, objective='l2', **k), 'rf': rf_block}   # gbm : perte L1, gbmsq : perte L2
# Petit réglage de LightGBM (perte L2), choisi sur la validation uniquement ; une variante change un seul aspect à la fois.
GBM_TUNING = {'gbmsq_slow': dict(learning_rate=0.02, n_estimators=1500),             # apprentissage plus lent, plus d'arbres
              'gbmsq_deep': dict(num_leaves=63, min_child_samples=100),              # arbres plus riches, feuilles plus peuplées
              'gbmsq_small': dict(num_leaves=15, n_estimators=1000, colsample_bytree=0.3),   # arbres plus simples (moins de variance)
              'gbmsq_short': dict(window=728)}                                       # 2 ans d'historique au lieu de 4 (dérive)
for _k, _v in GBM_TUNING.items():
    NONLINEAR[_k] = lambda *a, _v=_v, **k: gbm_block(*a, objective='l2', **_v, **k)


def run_dnn(market, retrain_every=7, extra_data=None):
    """DNN de substitution (MLP 2 couches, sortie 24 h) : remplace le DNN de l'article quand ses prévisions publiées
    n'existent pas (données récentes). Mêmes variables et transformation que le LEAR, ensemble de 4 initialisations,
    réentraîné toutes les semaines."""
    df, X, D, Y, tests = prepare_lear(market, extra_data)
    first = tests[0]
    preds = np.empty((TEST_DAYS, 24))
    for start in range(first, first + TEST_DAYS, retrain_every):
        stop = min(start + retrain_every, first + TEST_DAYS)
        preds[start - first:stop - first] = dnn_block(X, D, Y, start, stop, gap=gap(market))
        print(market, 'dnn', start - first, flush=True)
    return pd.DataFrame({'Ensemble': preds.ravel()}, index=df.index[-TEST_DAYS * 24:])


def protocol_days(tests, part):
    """Jours calculés : tests = les VAL_DAYS + TEST_DAYS derniers jours ; part = val, test ou all."""
    return {'val': tests[:VAL_DAYS], 'test': tests[VAL_DAYS:], 'all': tests}[part]


def protocol_path(market, model, part):
    return os.path.join(ROOT, 'results', 'protocol', f'{market}_{END}_{model}_{part}.csv')


def _index(df, tests, days):
    """Index horaire des jours `days` (sous-ensemble contigu de `tests`, qui finit au dernier jour des données)."""
    return df.index[-(len(tests) - tests.index(days[0])) * 24:][:len(days) * 24]


def _lear_clips(X, D, Y, t, window, gap=0):
    out, lo, hi, sy = lear_raw(X, D, Y, t, window, gap)
    return {c: bound(out, lo, hi, sy, m) for c, m in CLIPS.items()}


def run_protocol(market, models, part):
    """Calcul local (8 cœurs) de plusieurs LEAR sur la validation ou le test, toutes marges du garde-fou à la fois.
    Toutes les tâches (modèle, fenêtre, jour) partagent un même pool ; chaque modèle est enregistré dès qu'il est
    terminé (results/protocol/<marché>_<fin>_<modèle>_<part>.csv) et ignoré s'il existe déjà (reprise possible)."""
    os.makedirs(os.path.join(ROOT, 'results', 'protocol'), exist_ok=True)
    todo = [m for m in models if not os.path.exists(protocol_path(market, m, part))]
    for m in [m for m in todo if m.split('+')[0] in NONLINEAR]:   # modèles non linéaires : réentraînés chaque semaine
        df, X, D, Y, tests = prepare_lear(market, m.split('+', 1)[1] if '+' in m else None, VAL_DAYS + TEST_DAYS)
        days = protocol_days(tests, part)
        block = NONLINEAR[m.split('+')[0]]
        preds = [block(X, D, Y, s, min(s + 7, days[-1] + 1), gap=gap(market)) for s in days[::7]]
        pd.DataFrame({'Ensemble': np.vstack(preds).ravel()}, index=_index(df, tests, days)).to_csv(protocol_path(market, m, part))
        print(market, END, m, part, 'saved', flush=True)
    todo = [m for m in todo if m.split('+')[0] not in NONLINEAR]
    data, tasks = {}, []
    for m in todo:
        df, X, D, Y, tests = prepare_lear(market, m.split('+', 1)[1] if '+' in m else None, VAL_DAYS + TEST_DAYS)
        days = protocol_days(tests, part)
        data[m] = (_index(df, tests, days), days, {})
        tasks += [(m, w, t, X, D, Y) for w in WINDOWS for t in days]
    left = {m: len(WINDOWS) * len(data[m][1]) for m in todo}
    run = Parallel(n_jobs=-1, return_as='generator', batch_size=1, pre_dispatch='2*n_jobs')
    for (m, w, t, *_), res in zip(tasks, run(delayed(_lear_clips)(X, D, Y, t, w, gap(market)) for m, w, t, X, D, Y in tasks)):
        data[m][2][(w, t)] = res
        left[m] -= 1
        if left[m] == 0:
            index, days, r = data[m]
            out = pd.DataFrame({f'{w}_{c}': np.concatenate([r[(w, t)][c] for t in days]) for w in WINDOWS for c in CLIPS}, index=index)
            for c in CLIPS:
                out[f'Ensemble_{c}'] = out[[f'{w}_{c}' for w in WINDOWS]].mean(axis=1)
            out.to_csv(protocol_path(market, m, part))
            data[m] = None
            print(market, END, m, part, 'saved', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'protocol':   # python src/modeling/epf.py protocol <marché> <fin_test> <val|test> <modèle1,modèle2,...>
        END = sys.argv[3]
        run_protocol(sys.argv[2], sys.argv[5].split(','), sys.argv[4])
        sys.exit()
    model, market = sys.argv[1], sys.argv[2]
    END = sys.argv[3] if len(sys.argv) > 3 else None
    tag = f'{market}_{END}' if END else market
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    if model == 'lear':
        out = run_lear(market)
    elif model == 'learx':
        out = run_lear(market, neighbor=True)
    elif model == 'lgbm':
        out = run_lgbm(market)
    elif model.startswith('lear+'):   # lear+fuels, lear+neighbors, lear+all, lear+all+coal, ... (voir GROUPS)
        out = run_lear(market, extra_data=model.split('+', 1)[1])
    elif model.startswith('dnn'):   # dnn, dnn+all, ...
        out = run_dnn(market, extra_data=model.split('+', 1)[1] if '+' in model else None)
    out.to_csv(os.path.join(ROOT, 'results', f'{tag}_{model}.csv'))
    print('saved', tag, model)
