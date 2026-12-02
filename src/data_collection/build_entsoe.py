"""Variables d'indisponibilité ENTSO-E telles qu'elles étaient connues avant l'enchère (aucune information postérieure).
Pour chaque jour prévu J (jour UTC, comme le reste des données), on ne garde de chaque annonce que sa dernière version
publiée au plus tard en J-1 à 10h UTC (11h ou 12h heure de Paris, donc avant l'enchère de 12h). Une annonce annulée ou
pas encore publiée compte pour 0.
- data/entsoe/outages_gen_<zone>.csv : puissance indisponible (MW, moyenne des 24 h de J) par filière
- data/entsoe/outages_tx_<zone>.csv  : nombre d'indisponibilités de lignes actives en J (en jours-annonces) par frontière
Contrôle : mêmes séries calculées avec la dernière version connue aujourd'hui (_final), pour mesurer ce qu'on aurait perdu
ou gagné à tort en utilisant les données révisées.
Usage : python src/data_collection/build_entsoe.py [DE FR]"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from download_entsoe import RAW, OUT, START, END, EIC, BORDERS

CUTOFF = pd.Timedelta(hours=14)   # J - 14 h = J-1 à 10h UTC
FUELS = {'B14': 'nuclear', 'B02': 'lignite', 'B05': 'coal', 'B04': 'gas', 'B10': 'hydro', 'B11': 'hydro', 'B12': 'hydro'}
H = int((END - START) / pd.Timedelta(hours=1))
NDAYS = H // 24


def _hours(t):
    return (t - START) / pd.Timedelta(hours=1)


def _add(arr, a, b, q, lo, hi):
    """arr[h] += q x (part de l'heure h couverte par [a, b)), limité aux heures [lo, hi)."""
    a, b = max(a, lo), min(b, hi)
    if b <= a:
        return
    h = np.arange(int(np.floor(a)), int(np.ceil(b)))
    arr[h] += q * (np.minimum(b, h + 1) - np.maximum(a, h))


def _max(arr, a, b, q, lo, hi):
    """arr[h] = max(arr[h], q x part de l'heure h couverte par [a, b)), limité aux heures [lo, hi)."""
    a, b = max(a, lo), min(b, hi)
    if b <= a:
        return
    h = np.arange(int(np.floor(a)), int(np.ceil(b)))
    arr[h] = np.maximum(arr[h], q * (np.minimum(b, h + 1) - np.maximum(a, h)))


def _windows(versions, final):
    """(version, première heure, dernière heure exclue) : heures des jours J pour lesquels cette version est la dernière connue."""
    if final:
        return [(versions[-1], 0, H)]
    out = []
    for k, v in enumerate(versions):
        nxt = versions[k + 1]['created'] if k + 1 < len(versions) else pd.Timestamp('2100-01-01', tz='UTC')
        lo = int(np.ceil((v['created'] + CUTOFF - START) / pd.Timedelta(days=1))) * 24
        hi = int(np.ceil((nxt + CUTOFF - START) / pd.Timedelta(days=1))) * 24
        if hi > lo:
            out.append((v, max(lo, 0), min(hi, H)))
    return out


def gen(zone, final=False):
    with open(os.path.join(RAW, f'versions_gen_{zone}.pkl'), 'rb') as f:
        ann = pickle.load(f)
    cols = sorted(set(FUELS.values())) + ['other']
    # plusieurs annonces peuvent couvrir le même groupe au même moment (arrêt prévu + panne, annonces en double) :
    # on garde par groupe et par heure la plus grande indisponibilité, puis on somme les groupes de chaque filière
    units = {}
    for i, versions in enumerate(ann.values()):
        for v, lo, hi in _windows(versions, final):
            if v['status'] in ('A09', 'A13'):   # annulée, retirée
                continue
            for u in v['units']:
                if not np.isfinite(u['nominal']):
                    continue
                arr = units.setdefault((FUELS.get(u['psr'], 'other'), u['name']), np.zeros(H, dtype=np.float32))
                for a, b, q in u['segments']:
                    _max(arr, _hours(a), _hours(b), max(u['nominal'] - q, 0.0), lo, hi)
        if i % 2000 == 0:
            print(f'gen {zone} {"final" if final else "J-1"} : {i}/{len(ann)} annonces', flush=True)
    arr = {c: np.zeros(H) for c in cols}
    for (c, _), a in units.items():
        arr[c] += a
    idx = pd.date_range(START, periods=NDAYS, freq='D').tz_localize(None)
    return pd.DataFrame({c: arr[c][:NDAYS * 24].reshape(-1, 24).mean(1) for c in cols}, index=idx)


def tx(zone, final=False):
    with open(os.path.join(RAW, f'versions_tx_{zone}.pkl'), 'rb') as f:
        ann = pickle.load(f)
    name = {v: k for k, v in EIC.items()}
    arr = {n: np.zeros(H) for n in BORDERS[zone]}
    for versions in ann.values():
        for v, lo, hi in _windows(versions, final):
            if v['status'] in ('A09', 'A13'):
                continue
            ends = {name.get(e) for u in v['units'] for e in (u['in'], u['out'])} - {zone, None}
            for n in ends & set(arr):
                _add(arr[n], _hours(v['start']), _hours(v['end']), 1.0, lo, hi)
    idx = pd.date_range(START, periods=NDAYS, freq='D').tz_localize(None)
    return pd.DataFrame({n: arr[n][:NDAYS * 24].reshape(-1, 24).mean(1) for n in arr}, index=idx)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for z in sys.argv[1:] or ['DE', 'FR']:
        for kind, fn in (('gen', gen), ('tx', tx)):
            if not os.path.exists(os.path.join(RAW, f'versions_{kind}_{z}.pkl')):
                print(kind, z, 'pas encore téléchargé', flush=True)
                continue
            known, final = fn(z), fn(z, final=True)
            known.round(1).to_csv(os.path.join(OUT, f'outages_{kind}_{z}.csv'))
            final.round(1).to_csv(os.path.join(OUT, f'outages_{kind}_{z}_final.csv'))
            gap = (final - known).abs().mean() / final.abs().mean().replace(0, np.nan)
            print(f'{kind} {z} : moyennes {known.mean().round(1).to_dict()}', flush=True)
            print(f'{kind} {z} : écart relatif moyen avec la version finale (révisions) {gap.round(3).to_dict()}', flush=True)
