"""Données additionnelles pour l'Allemagne récente :
- prix day-ahead des zones voisines (energy-charts.info, CC BY 4.0) -> data/neighbors_recent.csv (horaire UTC)
- combustibles : gaz TTF (TTF=F) et carbone (ETF KRBN, proxy EUA) via Yahoo Finance -> data/fuels.csv (journalier)
- flux transfrontaliers de l'Allemagne (energy-charts.info, CC BY 4.0) -> data/flows_DE_recent.csv (horaire UTC, GW) :
  cbet_<pays> = échanges commerciaux programmés, cbpf_<pays> = flux physiques ; 'sum' = solde total
- charbon API2 Rotterdam (MTF=F) et pétrole Brent (BZ=F) via Yahoo Finance -> data/fuels_extra.csv (journalier)
Usage : python src/data_collection/download_extra.py neighbors|fuels|flows|fuels_extra"""
import os
import sys
import pandas as pd
from download_recent import get, series, API, ROOT

ZONES = ['FR', 'NL', 'AT', 'BE', 'CH', 'DK1', 'PL', 'CZ']


def neighbors(first_year=2018):
    cols = {}
    for z in ZONES:
        parts = []
        for y in range(first_year, pd.Timestamp.today().year + 1):
            try:
                parts.append(series(get(f'{API}/price?bzn={z}&start={y}-01-01&end={y}-12-31'), 'price'))
            except Exception as e:
                print(z, y, 'échec', e, flush=True)
        if parts:
            cols[z] = pd.concat(parts).groupby(level=0).mean()
        print(z, 'ok', flush=True)
    pd.DataFrame(cols).to_csv(os.path.join(ROOT, 'data', 'neighbors_recent.csv'))


def flows(first_year=2018):
    cols = {}
    for ep in ('cbet', 'cbpf'):
        parts = {}
        for y in range(first_year, pd.Timestamp.today().year + 1):
            js = get(f'{API}/{ep}?country=de&start={y}-01-01&end={y}-12-31')
            for c in (js or {}).get('countries', []):
                c = {'unix_seconds': js['unix_seconds'], 'data': c['data'], 'name': c['name']}
                parts.setdefault(c['name'], []).append(series(c, 'data'))
            print(ep, y, 'ok', flush=True)
        for name, v in parts.items():
            cols[f'{ep}_{name.replace(" ", "_")}'] = pd.concat(v).groupby(level=0).mean()
    pd.DataFrame(cols).to_csv(os.path.join(ROOT, 'data', 'flows_DE_recent.csv'))


def fuels_extra():
    import yfinance as yf
    out = {}
    for name, t in [('Coal_API2', 'MTF=F'), ('Brent', 'BZ=F')]:
        d = yf.download(t, start='2017-06-01', progress=False, auto_adjust=True)['Close']
        out[name] = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
    pd.DataFrame(out).to_csv(os.path.join(ROOT, 'data', 'fuels_extra.csv'))
    print(pd.DataFrame(out).describe())


def fuels():
    import yfinance as yf
    out = {}
    for name, t in [('TTF', 'TTF=F'), ('CO2', 'KRBN')]:
        d = yf.download(t, start='2017-06-01', progress=False, auto_adjust=True)['Close']
        out[name] = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
    pd.DataFrame(out).to_csv(os.path.join(ROOT, 'data', 'fuels.csv'))
    print(pd.DataFrame(out).describe())


if __name__ == '__main__':
    {'neighbors': neighbors, 'fuels': fuels, 'flows': flows, 'fuels_extra': fuels_extra}[sys.argv[1]]()
