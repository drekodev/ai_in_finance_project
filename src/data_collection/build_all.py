"""Construit des CSV horaires (UTC) à partir du cache brut data/raw/ec/ rempli par download_all.py.
Sorties dans data/ec/ :
- price_dayahead.csv : prix day-ahead, une colonne par zone de prix
- country_<cc>.csv : production réalisée par filière (gen_*), production totale (tot_*), prévisions de charge et
  d'EnR (fc_<type>_<horizon>), échanges commerciaux (cbet_*) et flux physiques (cbpf_*)
- spot_<cc>.csv : séries des graphiques « prix spot » (dont intraday ID1/ID3/moyenne, CO2, gaz) quand elles existent
- available_<cc>.csv (journalier) : puissance disponible / indisponible / installée par filière
- filling_level.csv (journalier), futures_<cc>.csv (journalier), installed_<cc>.csv (mensuel)
Usage : python src/data_collection/build_all.py"""
import os
import re
import json
import pandas as pd
import glob
from download_all import RAW, ROOT, API, SITE, YEARS, COUNTRIES, BZN, fetch, cache_path

OUT = os.path.join(ROOT, 'data', 'ec')


def cached(url):
    return fetch(url) if os.path.exists(cache_path(url)) else None


def cached_series(base):
    """Toutes les réponses en cache d'une série de l'API (requêtes annuelles et requêtes sur toute la période)."""
    out = {}
    for path in sorted(glob.glob(glob.escape(cache_path(base)[:-5]) + '_start_*.json')):
        with open(path, encoding='utf-8') as f:
            for n, s in api_series(json.load(f)).items():
                out.setdefault(n, []).append(s)
    return {n: pd.concat(v).groupby(level=0).mean() for n, v in out.items()}


def hourly(idx, values):
    s = pd.Series(values, index=idx, dtype=float)
    return s[~s.index.duplicated()].resample('1h').mean()


def api_series(js):
    """Toutes les séries nommées d'une réponse de l'API v1, sous forme {nom: série horaire}."""
    if not js or 'unix_seconds' not in js:
        return {}
    idx = pd.to_datetime(js['unix_seconds'], unit='s')
    out = {}
    for key in ('price', 'forecast_values'):
        if js.get(key):
            out[key] = hourly(idx, js[key])
    for key in ('production_types', 'countries'):
        for c in js.get(key) or []:
            if c.get('data'):
                out[c['name']] = hourly(idx, c['data'])
    return out


def chart_frame(js):
    """Fichier de données d'un graphique du site -> DataFrame (index UTC)."""
    if not js:
        return None
    js = js if isinstance(js, list) else [js]
    head = next((e for e in js if e.get('xAxisValues')), None)
    if head is None:
        return None
    x = head['xAxisValues']
    if head.get('xAxisFormat') == 'unixTime':
        idx = pd.to_datetime(x, unit='ms')
    else:
        idx = pd.to_datetime(x, format='%d.%m.%Y', errors='coerce')
    cols = {}
    for e in js:
        n = e.get('name')
        n = n[0] if isinstance(n, list) else n
        n = n.get('en') if isinstance(n, dict) else str(n)
        n = re.sub(r'\((DE-AT-LU, DE-LU|DE-AT-LU)\)', '(DE-LU)', n)   # zone DE-AT-LU avant octobre 2018
        d = e.get('data')
        if d and len(d) == len(idx):
            d = [v[1] if isinstance(v, list) else v for v in d]
            cols[n] = pd.Series(d, index=idx, dtype=float)
    df = pd.DataFrame(cols)
    return df[~df.index.duplicated()] if len(df) else None


def concat(frames):
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return None
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep='last')].sort_index()


def save(df, name):
    if df is not None and len(df):
        df.dropna(axis=1, how='all').to_csv(os.path.join(OUT, name))
        print(name, df.shape, df.index.min(), df.index.max(), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    prices = {b: cached_series(f'{API}/price?bzn={b}').get('price') for b in BZN}
    save(pd.DataFrame({b: p for b, p in prices.items() if p is not None}), 'price_dayahead.csv')

    for c in COUNTRIES:
        req = {'gen': f'{API}/public_power?country={c}', 'tot': f'{API}/total_power?country={c}',
               'cbet': f'{API}/cbet?country={c}', 'cbpf': f'{API}/cbpf?country={c}'}
        for ft, tag in (('day-ahead', 'da'), ('week-ahead', 'wa'), ('intraday', 'id')):
            for pt in ('load', 'solar', 'wind_onshore', 'wind_offshore'):
                req[f'fc_{pt}_{tag}'] = f'{API}/public_power_forecast?country={c}&production_type={pt}&forecast_type={ft}'
        cols = {}
        for pre, base in req.items():
            for n, ser in cached_series(base).items():
                cols[pre if n == 'forecast_values' else f'{pre}_{n}'.replace(' ', '_')] = ser
        if cols:
            save(pd.DataFrame(cols), f'country_{c}.csv')

        spot = concat([chart_frame(cached(f'{SITE}/price_spot_market/data/{c}/year_{y}.json')) for y in YEARS])
        save(spot.resample('1h').mean() if spot is not None else None, f'spot_{c}.csv')
        save(concat([chart_frame(cached(f'{SITE}/power_available/data/{c}/eex_year_{y}.json')) for y in YEARS]),
             f'available_{c}.csv')
        save(chart_frame(cached(f'{SITE}/price_futures/data/{c}/power_year.json')), f'futures_{c}.csv')
        js = cached(f'{API}/installed_power?country={c}&time_step=monthly&installation_decommission=false')
        if js and js.get('time'):
            save(pd.DataFrame({p['name']: p['data'] for p in js.get('production_types', [])},
                              index=js['time']), f'installed_{c}.csv')

    fill = [chart_frame(cached(f'{SITE}/filling_level/data/{c}/year_storage.json')) for c in COUNTRIES]
    fill = [f.add_prefix(f'{c}_') for c, f in zip(COUNTRIES, fill) if f is not None]
    save(pd.concat(fill, axis=1, sort=True) if fill else None, 'filling_level.csv')

    spot = os.path.join(OUT, 'spot_de.csv')
    if os.path.exists(spot):   # intraday allemand (demandé à part)
        df = pd.read_csv(spot, index_col=0, parse_dates=True)
        save(df[[k for k in df.columns if 'Intraday' in k]], os.path.join('..', 'intraday_DE_recent.csv'))


if __name__ == '__main__':
    main()
