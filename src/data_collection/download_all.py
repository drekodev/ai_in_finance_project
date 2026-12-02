"""Téléchargement exhaustif energy-charts.info (Fraunhofer ISE, CC BY 4.0), tous pays, 2018 → aujourd'hui.
1) API publique (api.energy-charts.info) : prix day-ahead de toutes les zones, production réalisée par filière,
   prévisions (day-ahead, week-ahead, intraday) de charge/solaire/éolien, échanges commerciaux et flux physiques,
   production totale, puissance installée.
2) Fichiers de données des graphiques du site (energy-charts.info/charts/.../data/...) : prix spot dont intraday
   (ID1, ID3, moyenne continue, enchère intraday), CO2 et gaz ; puissance disponible ; remplissage des réservoirs ;
   contrats à terme.
Chaque réponse est mise en cache dans data/raw/ec/ (reprise possible), une requête toutes les 4 s.
L'API accepte toute la période en une requête (vérifié : résultats identiques aux requêtes annuelles).
Usage : python src/data_collection/download_all.py [api|charts]  (sans argument : les deux)"""
import os
import re
import sys
import json
import time
import pandas as pd
from download_recent import get, API, ROOT

RAW = os.path.join(ROOT, 'data', 'raw', 'ec')
SITE = 'https://energy-charts.info/charts'
YEARS = range(2018, pd.Timestamp.today().year + 1)
# eu (agrégat) et ge, xk, md, cy (hors marché couplé) retirés
COUNTRIES = ['de', 'fr', 'it', 'es', 'nl', 'be', 'at', 'ch', 'pl', 'cz', 'dk', 'no', 'se', 'fi', 'pt', 'uk', 'ie',
             'lu', 'sk', 'si', 'hu', 'hr', 'ro', 'bg', 'gr', 'rs', 'ba', 'me', 'mk', 'ee', 'lv', 'lt', 'ua']
BZN = ['DE-LU', 'FR', 'IT-North', 'IT-Centre-North', 'IT-Centre-South', 'IT-South', 'IT-Calabria', 'IT-Sicily',
       'IT-Sardinia', 'IT-SACOAC', 'IT-SACODC', 'IT-Brindisi', 'IT-Foggia', 'IT-GR', 'IT-Priolo', 'IT-Rossano',
       'IT-North-AT', 'IT-North-CH', 'IT-North-SI', 'IT-North-FR', 'ES', 'PT', 'NL', 'BE', 'AT', 'CH', 'PL', 'CZ',
       'SK', 'SI', 'HU', 'HR', 'RO', 'BG', 'GR', 'RS', 'ME', 'DK1', 'DK2', 'NO1', 'NO2', 'NO2NSL', 'NO3', 'NO4',
       'NO5', 'SE1', 'SE2', 'SE3', 'SE4', 'FI', 'EE', 'LV', 'LT', 'IE(SEM)', 'UA-IPS', 'UA-BEI', 'DE-AT-LU']


def cache_path(url):
    return os.path.join(RAW, re.sub(r'[^A-Za-z0-9._-]+', '_', url.split('//', 1)[1]) + '.json')


def fetch(url):
    """Télécharge url (via get(), 4 s entre requêtes) sauf si déjà en cache ; renvoie le JSON ou None."""
    path = cache_path(url)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    js = get(url)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(js, f)   # None (404) est aussi mis en cache
    return js


def api_bases():
    """Une URL sans dates par série de l'API (par ordre de priorité)."""
    for b in BZN:
        yield f'{API}/price?bzn={b}'
    for c in COUNTRIES:
        yield f'{API}/public_power?country={c}'
        for pt in ('load', 'solar', 'wind_onshore', 'wind_offshore'):
            yield f'{API}/public_power_forecast?country={c}&production_type={pt}&forecast_type=day-ahead'
        for ep in ('cbet', 'cbpf', 'total_power'):
            yield f'{API}/{ep}?country={c}'
    for c in COUNTRIES:
        for ft in ('week-ahead', 'intraday'):
            for pt in ('load', 'solar', 'wind_onshore', 'wind_offshore'):
                yield f'{API}/public_power_forecast?country={c}&production_type={pt}&forecast_type={ft}'


def api_urls():
    """Une seule requête par série pour toute la période, en sautant les années déjà en cache
    (le premier passage téléchargeait année par année)."""
    for base in api_bases():
        missing = [y for y in YEARS if not os.path.exists(cache_path(f'{base}&start={y}-01-01&end={y}-12-31'))]
        if missing:
            yield f'{base}&start={missing[0]}-01-01&end={YEARS[-1]}-12-31'
    for c in COUNTRIES:
        yield f'{API}/installed_power?country={c}&time_step=monthly&installation_decommission=false'


def chart_urls():
    for c in COUNTRIES:
        yield f'{SITE}/filling_level/data/{c}/year_storage.json'
        yield f'{SITE}/price_futures/data/{c}/power_year.json'
        for y in YEARS:
            yield f'{SITE}/price_spot_market/data/{c}/year_{y}.json'
            yield f'{SITE}/power_available/data/{c}/eex_year_{y}.json'


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    which = sys.argv[1:] or ['charts', 'api']
    urls = [u for w in which for u in {'api': api_urls, 'charts': chart_urls}[w]()]
    todo = [u for u in urls if not os.path.exists(cache_path(u))]
    print(len(urls) - len(todo), 'déjà en cache,', len(todo), 'à télécharger', flush=True)
    t0 = time.time()
    for i, u in enumerate(todo):
        js = fetch(u)
        eta = (time.time() - t0) / (i + 1) * (len(todo) - i - 1) / 3600
        urls = todo
        print(f'{i + 1}/{len(urls)} ({100 * (i + 1) / len(urls):.1f} %, reste ~{eta:.1f} h)',
              'ok' if js else 'absent', u, flush=True)
