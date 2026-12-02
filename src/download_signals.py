"""Signaux publiés le matin de J-1, avant l'enchère day-ahead de 12h (voir docs/PISTES_DONNEES.md, priorité A,
et docs/SIGNAUX_J-1.md pour les heures de publication vérifiées).
- reserves : prix des réserves d'équilibrage achetées en J-1 (ou avant) pour le jour J, regelleistung.net, sans clé.
             FCR (enchère commune : prix allemand et français), aFRR et mFRR (Allemagne), tranches de 4 h en heure allemande
             -> data/other/reserves.csv (horaire UTC, EUR par MW et par heure de réserve)
- eua      : enchères primaires de quotas CO2 (EEX, sans clé), une ligne par jour d'enchère, avec l'heure du résultat
             -> data/other/eua_auction.csv (journalier, jours d'enchère seulement)
- tempo    : couleur Tempo de RTE (open data RTE, sans clé)
             -> data/other/tempo.csv (journalier, jour local, indicateurs blanc et rouge)
Cache brut : data/raw/other/<source>/ (une requête n'est jamais refaite, sauf l'année EEX ou la saison Tempo en cours).
Usage : python -u src/download_signals.py [tempo] [eua] [reserves]   (sans argument : tout)"""
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'other')
OUT = os.path.join(ROOT, 'data', 'other')
TODAY = pd.Timestamp.today().normalize()
T0 = time.time()

# Premier jour de livraison publié par l'API (vide avant) : tranches de 4 h quotidiennes aFRR/mFRR depuis le 12/07/2018,
# FCR quotidienne depuis le 01/07/2019 (appels d'offres hebdomadaires avant, absents de l'API)
RES_START = {'FCR': '2019-07-01', 'aFRR': '2018-07-12', 'mFRR': '2018-07-12'}
RES_URL = 'https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview'
EUA_ZIP = ('https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report/'
           'Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip')
EUA_YEAR = 'https://public.eex-group.com/eex/eua-auction-report/emission-spot-primary-market-auction-report-{y}-data.xlsx'
TEMPO_URL = 'https://www.services-rte.com/cms/open_data/v1/tempo'


def log(msg, i=None, n=None):
    el = time.time() - T0
    eta = f', reste environ {int(el / i * (n - i))} s' if i and n else ''
    print(f'[{int(el // 60)} min {int(el % 60):02d} s{eta}] {msg}', flush=True)


def fetch(source, name, url, params=None, refresh=False):
    """GET mis en cache (octets bruts), 5 essais. refresh=True retélécharge (fichier encore modifié par la source)."""
    path = os.path.join(RAW, source, name)
    if refresh or not os.path.exists(path):
        r = None
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, headers={'User-Agent': 'Mozilla/5.0'}, timeout=120)
                if r.status_code == 200:
                    break
                log(f'  {name} : code {r.status_code}, nouvel essai')
            except requests.RequestException as e:
                log(f'  {name} : {e}, nouvel essai')
            time.sleep(5 * (attempt + 1))
        if r is None or r.status_code != 200:
            raise RuntimeError(f'{name} : échec après 5 essais')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.tmp', 'wb') as f:
            f.write(r.content)
        os.replace(path + '.tmp', path)
    with open(path, 'rb') as f:
        return f.read()


# ---------- réserves (regelleistung.net) ----------

def _res_rows(kind, day, content):
    """Lignes (jour, tranche 0..5, série, prix en EUR/MW/h) d'un fichier de résultats. Les noms de colonnes changent
    selon l'époque (DE_… puis GERMANY_…) et l'unité aussi : EUR/MW pour toute la tranche, puis (EUR/MW)/h."""
    df = pd.read_excel(io.BytesIO(content))
    if df.empty:
        return []
    prod = df['PRODUCTNAME'] if 'PRODUCTNAME' in df else df['PRODUCT']
    if kind == 'FCR':
        cols = {f'fcr_{cc}': next(c for c in df.columns if c.split('_')[0] in names and 'SETTLEMENTCAPACITY_PRICE' in c)
                for cc, names in (('DE', ('DE', 'GERMANY')), ('FR', ('FR', 'FRANCE')))}
    else:
        cols = {f'{kind.lower()}_{{d}}_DE': next(c for c in df.columns if c.startswith('GERMANY_MARGINAL_CAPACITY_PRICE'))}
        if kind == 'aFRR':
            cols['afrr_{d}_avg_DE'] = next(c for c in df.columns if c.startswith('GERMANY_AVERAGE_CAPACITY_PRICE'))
    rows = []
    for k, p in enumerate(prod):
        direction, h0, h1 = p.rsplit('_', 2)
        h0, h1 = int(h0), int(h1)
        for name, col in cols.items():
            v = pd.to_numeric(df[col].iloc[k], errors='coerce')
            if '/h' not in col:   # prix pour toute la tranche -> prix par heure
                v = v / (h1 - h0)
            for b in range(h0 // 4, h1 // 4):
                rows.append((day, b, name.format(d=direction.lower()), v))
    return rows


def reserves():
    tasks = [(kind, d) for kind, s in RES_START.items() for d in pd.date_range(s, TODAY)]
    n, rows, empty, done = len(tasks), [], {k: [] for k in RES_START}, 0
    log(f'réserves : {n} fichiers (un par type et par jour de livraison), 4 requêtes en parallèle')

    def one(kind, d):
        day = d.strftime('%Y-%m-%d')
        # le jour en cours et le lendemain peuvent encore manquer : jamais mis en cache tant qu'ils sont récents
        content = fetch('reserves', f'{kind}_{day}.xlsx', RES_URL, dict(date=day, exportFormat='xlsx', market='CAPACITY',
                                                                      productTypes=kind), refresh=d >= TODAY - pd.Timedelta(days=1))
        return kind, d, content

    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(one, kind, d) for kind, d in tasks]
        for f in as_completed(futures):
            kind, d, content = f.result()
            r = _res_rows(kind, d, content)
            if not r:
                empty[kind].append(d.date())
            rows += r
            done += 1
            if done % 200 == 0 or done == n:
                log(f'réserves : {done}/{n} fichiers lus, {sum(map(len, empty.values()))} vides', done, n)
    for kind, days in empty.items():
        if days:
            log(f'  {kind} : {len(days)} jours sans résultat, par exemple {[str(x) for x in days[:5]]}')
    t = pd.DataFrame(rows, columns=['day', 'block', 'series', 'value'])
    t = t.groupby(['day', 'block', 'series'])['value'].mean().unstack('series')
    # heures UTC -> jour et heure en heure allemande -> tranche de 4 h (les jours de changement d'heure en découlent)
    utc = pd.date_range(pd.Timestamp(min(RES_START.values())) - pd.Timedelta(hours=2), TODAY + pd.Timedelta(hours=22), freq='h')
    loc = utc.tz_localize('UTC').tz_convert('Europe/Berlin').tz_localize(None)
    key = pd.MultiIndex.from_arrays([loc.normalize(), loc.hour // 4], names=['day', 'block'])
    out = t.reindex(key)
    out.index = pd.Index(utc, name='utc')
    out = out.dropna(how='all')
    out = out[sorted(out.columns)]
    out.to_csv(os.path.join(OUT, 'reserves.csv'))
    log(f'reserves.csv : {len(out)} heures, du {out.index[0]} au {out.index[-1]} ; première valeur par colonne : '
        f'{ {c: str(out[c].first_valid_index()) for c in out} } ; part manquante : {out.isna().mean().round(3).to_dict()}')


# ---------- enchères de quotas CO2 (EEX) ----------

def _eua_table(content):
    x = pd.read_excel(io.BytesIO(content), header=None)
    r = x.index[x.astype(str).apply(lambda c: c.str.strip()).eq('Date').any(axis=1)][0]   # ligne d'en-tête (position variable)
    x.columns = [str(c).strip() for c in x.iloc[r]]
    x = x.iloc[r + 1:]
    x = x[pd.to_datetime(x['Date'], errors='coerce').notna()]   # lignes de notes en fin de tableau
    col = lambda start: next(c for c in x.columns if c.startswith(start))
    t = pd.DataFrame({'date': pd.to_datetime(x['Date']).dt.normalize(),
                      'time': pd.to_datetime(x['Time'].astype(str), errors='coerce') if 'Time' in x else pd.NaT,
                      'name': x['Auction Name'].astype(str), 'contract': x['Contract'].astype(str),
                      'status': x['Status'].astype(str) if 'Status' in x else 'successful',
                      'price': pd.to_numeric(x[col('Auction Price')], errors='coerce'),
                      'volume': pd.to_numeric(x[col('Auction Volume')], errors='coerce'),
                      'bids': pd.to_numeric(x[col('Total Amount of Bids')], errors='coerce'),
                      'bidders': pd.to_numeric(x[col('Total Number of Bidders')], errors='coerce')})
    return t


def eua():
    z = zipfile.ZipFile(io.BytesIO(fetch('eua', 'history_2012_2025.zip', EUA_ZIP)))
    frames = []
    for name in sorted(z.namelist()):
        if name.endswith(('.xls', '.xlsx')) and int(re.search(r'(\d{4})-data', name.split('/')[-1]).group(1)) >= 2017:
            frames.append(_eua_table(z.read(name)))
            log(f'EUA : {name.split("/")[-1]}, {len(frames[-1])} enchères')
    for y in range(2026, TODAY.year + 1):
        frames.append(_eua_table(fetch('eua', f'{y}.xlsx', EUA_YEAR.format(y=y), refresh=y == TODAY.year)))
        log(f'EUA : année {y}, {len(frames[-1])} enchères')
    t = pd.concat(frames, ignore_index=True)
    # quotas généraux seulement (pas les quotas aviation EUAA), enchères menées à terme
    keep = ~t['contract'].str.startswith('EAA') & ~t['name'].str.contains('EUAA') & t['status'].str.lower().eq('successful')
    log(f'EUA : {len(t)} lignes, {int((~keep).sum())} écartées (aviation, annulées)')
    t = t[keep]
    t['hhmm'] = t['time'].dt.strftime('%H:%M:%S')
    g = t.groupby('date')
    out = pd.DataFrame({'eua_price': g.apply(lambda d: (d['price'] * d['volume']).sum() / d['volume'].sum(), include_groups=False),
                        'eua_cover': g['bids'].sum() / g['volume'].sum(),
                        'eua_volume': g['volume'].sum(), 'eua_bidders': g['bidders'].sum(),
                        'n_auctions': g.size(), 'result_time': g['hhmm'].max()})
    out.index.name = 'date'
    out.to_csv(os.path.join(OUT, 'eua_auction.csv'))
    late = out[out['result_time'] >= '11:30:00']
    log(f'eua_auction.csv : {len(out)} jours d\'enchère, du {out.index[0].date()} au {out.index[-1].date()} ; '
        f'heure du résultat de {out.result_time.min()} à {out.result_time.max()}, {len(late)} jours après 11:30')


# ---------- couleur Tempo (RTE) ----------

def tempo():
    last = TODAY.year if TODAY.month >= 9 else TODAY.year - 1   # la saison Tempo va du 1er septembre au 31 août
    colors, fallback = {}, {}
    seasons = range(2014, last + 1)
    for i, y in enumerate(seasons):
        s = f'{y}-{y + 1}'
        v = json.loads(fetch('tempo', f'{s}.json', TEMPO_URL, dict(season=s), refresh=y == last))
        for k, c in v['values'].items():
            if k.endswith('-fallback'):
                fallback[k[:10]] = c == 'true'
            else:
                colors[k] = c
        log(f'Tempo {s} : {len(colors)} jours cumulés', i + 1, len(seasons))
    c = pd.Series(colors).sort_index()
    c.index = pd.to_datetime(c.index)
    out = pd.DataFrame({'tempo_white': (c == 'WHITE').astype(int), 'tempo_red': (c == 'RED').astype(int)})
    out.index.name = 'date'
    out.to_csv(os.path.join(OUT, 'tempo.csv'))
    n_fb = sum(fallback.values())
    log(f'tempo.csv : {len(out)} jours, du {out.index[0].date()} au {out.index[-1].date()} ; {c.value_counts().to_dict()} ; '
        f'{n_fb} jours marqués « fallback »')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ['tempo', 'eua', 'reserves']
    for k, name in enumerate(todo):
        log(f'=== {name} ({k + 1}/{len(todo)})')
        globals()[name]()
    log('terminé')
