"""Télécharge des données récentes (2018 → aujourd'hui) depuis l'API publique energy-charts.info (Fraunhofer ISE,
licence CC BY 4.0, sans clé) et les met au format epftoolbox : Price, Exog1 = prévision de charge J-1,
Exog2 = prévision éolien + solaire J-1. Pas horaire en UTC (24 h par jour, pas de problème de changement d'heure).
Usage : python src/data_collection/download_recent.py DE|FR  ->  data/<marché>_recent.csv"""
import os
import sys
import json
import time
import urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
API = 'https://api.energy-charts.info'
ZONES = {'DE': ('DE-LU', 'de'), 'FR': ('FR', 'fr')}


DELAY = [4.0]   # attente entre requêtes, adaptée aux refus de l'API (HTTP 429)


def get(url):
    for k in range(10):
        time.sleep(DELAY[0])
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                js = json.load(r)
            DELAY[0] = max(4.0, DELAY[0] - 0.5)   # revient doucement vers 4 s
            return js
        except Exception as e:
            if getattr(e, 'code', None) in (400, 403, 404, 422):   # série inexistante (ex. éolien en mer FR avant 2023)
                return None
            wait = 30 * (k + 1)
            if getattr(e, 'code', None) == 429:
                DELAY[0] = min(DELAY[0] + 2, 30)
                ra = e.headers.get('Retry-After')
                wait = int(ra) if ra and ra.isdigit() else wait
            print(f'retry {k} (attente {wait} s, intervalle {DELAY[0]:.0f} s)', url, e, flush=True)
            time.sleep(wait)
    raise RuntimeError(url)


def series(js, key):
    if not js or not js.get(key):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(js[key], index=pd.to_datetime(js['unix_seconds'], unit='s'), dtype=float)
    return s.resample('1h').mean()   # le day-ahead est au pas de 15 min depuis le 01/10/2025


def main(market, first_year=2018):
    bzn, country = ZONES[market]
    parts = {k: [] for k in ('price', 'load', 'solar', 'wind_onshore', 'wind_offshore')}
    for y in range(first_year, pd.Timestamp.today().year + 1):
        start, end = f'{y}-01-01', f'{y}-12-31'
        parts['price'].append(series(get(f'{API}/price?bzn={bzn}&start={start}&end={end}'), 'price'))
        for pt in ('load', 'solar', 'wind_onshore', 'wind_offshore'):
            js = get(f'{API}/public_power_forecast?country={country}&production_type={pt}'
                     f'&forecast_type=day-ahead&start={start}&end={end}')
            parts[pt].append(series(js, 'forecast_values'))
        print(market, y, 'ok', flush=True)
    s = {k: pd.concat(v).groupby(level=0).mean() for k, v in parts.items()}
    df = pd.DataFrame({'Price': s['price'], 'Exog1': s['load'],
                       'Exog2': s['solar'].add(s['wind_onshore'], fill_value=0).add(s['wind_offshore'], fill_value=0)})
    # garder des journées complètes, interpoler les rares trous
    df = df.loc[df['Price'].first_valid_index().ceil('D'):]
    df = df.interpolate(limit=6).dropna()
    full = df.groupby(df.index.normalize()).size()
    df = df[df.index.normalize().isin(full[full == 24].index)]
    df = df.loc[:df.index.normalize()[-1] - pd.Timedelta(hours=1) + pd.Timedelta(days=1)]
    df.to_csv(os.path.join(ROOT, 'data', f'{market}_recent.csv'))
    print(market, df.index[0], df.index[-1], len(df) // 24, 'jours')


if __name__ == '__main__':
    main(sys.argv[1])
