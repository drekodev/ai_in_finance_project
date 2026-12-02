"""Domaine flow-based Core (JAO Publication Tool, API publique sans clé), publié vers 10h30 en J-1 pour le jour J, donc avant
l'enchère de 12h (handbook JAO Core, § 5.5). Ce ne sont PAS les résultats de l'enchère (endpoint netPos, exclu : fuite).
- maxNetPos : plus petite et plus grande net position (MW, négatif = import) de chaque zone, par heure
  -> data/jao/maxnetpos_core.csv
- maxExchanges (Maxbex) : échange maximal possible entre deux zones, par heure et par sens -> data/jao/maxbex_core.csv
Données disponibles depuis le lancement du flow-based Core (08/06/2022). Horaire UTC (moyenne horaire par précaution).
Cache brut : data/raw/jao/[<endpoint>/]<jour>.json (une requête n'est jamais refaite).
Usage : python src/data_collection/download_jao.py [maxNetPos|maxExchanges]"""
import os
import sys
import json
import time
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
API = 'https://publicationtool.jao.eu/core/api/data/'
OUTPUT = {'maxNetPos': 'maxnetpos_core.csv', 'maxExchanges': 'maxbex_core.csv'}
EP = sys.argv[1] if len(sys.argv) > 1 else 'maxNetPos'
RAW = os.path.join(ROOT, 'data', 'raw', 'jao', *([] if EP == 'maxNetPos' else [EP]))
START, END = pd.Timestamp('2022-06-01'), pd.Timestamp('2026-11-01')


def get(day):
    """Données de deux jours à partir de `day` (limite de l'API), mises en cache."""
    path = os.path.join(RAW, f'{day:%Y-%m-%d}.json')
    if not os.path.exists(path):
        for attempt in range(5):
            r = requests.get(API + EP, params={'FromUtc': f'{day:%Y-%m-%d}T00:00:00.000Z',
                                          'ToUtc': f'{day + pd.Timedelta(days=2):%Y-%m-%d}T00:00:00.000Z'}, timeout=120)
            if r.status_code == 200:
                break
            print(f'  {day.date()} : code {r.status_code}, nouvel essai', flush=True)
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        os.makedirs(RAW, exist_ok=True)
        with open(path, 'w') as f:
            f.write(r.text)
        time.sleep(0.2)
    with open(path) as f:
        return json.load(f)['data']


if __name__ == '__main__':
    days = pd.date_range(START, END - pd.Timedelta(days=1), freq='2D')
    t0, rows = time.time(), []
    for i, d in enumerate(days):
        rows += get(d)
        if (i + 1) % 25 == 0 or i + 1 == len(days):
            el = time.time() - t0
            left = el / (i + 1) * (len(days) - i - 1)
            print(f'{d.date()} : {len(rows)} lignes [{i + 1}/{len(days)}, écoulé {int(el // 60)} min, reste environ {int(left // 60)} min]', flush=True)
    df = pd.DataFrame(rows)
    df['dateTimeUtc'] = pd.to_datetime(df['dateTimeUtc']).dt.tz_localize(None)
    df = df.drop(columns='id').drop_duplicates('dateTimeUtc').set_index('dateTimeUtc').sort_index()
    df = df.dropna(axis=1, how='all').resample('h').mean()
    if EP == 'maxExchanges':   # 150 couples de zones : on ne garde que ceux de l'Allemagne et de la France
        df = df[[c for c in df.columns if '_DE' in c or '_FR' in c]]
    os.makedirs(os.path.join(ROOT, 'data', 'jao'), exist_ok=True)
    df.to_csv(os.path.join(ROOT, 'data', 'jao', OUTPUT[EP]))
    key = ['minDE', 'maxDE', 'minFR', 'maxFR'] if EP == 'maxNetPos' else ['border_DE_FR', 'border_FR_DE']
    print(f'{EP} enregistré : {len(df)} heures, du {df.index[0]} au {df.index[-1]}, '
          f'{df[key].isna().any(axis=1).mean():.1%} heures manquantes (DE/FR)', flush=True)
