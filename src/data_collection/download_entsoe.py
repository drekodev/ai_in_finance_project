"""Données ENTSO-E Transparency Platform (API REST, jeton personnel dans transparency_key.txt ou la variable ENTSOE_KEY).
- prévisions day-ahead de charge, d'éolien et de solaire de voisins supplémentaires -> data/entsoe/fc_<zone>.csv (horaire UTC, MW)
- indisponibilités des centrales (>= 100 MW, prévues et fortuites, document A80), avec TOUTES leurs versions
  -> data/raw/entsoe/versions_gen_<zone>.pkl
- indisponibilités des lignes entre zones (document A78), avec toutes leurs versions -> data/raw/entsoe/versions_tx_<zone>.pkl
Les variables « telles que connues en J-1 à 10h UTC » sont construites ensuite par src/data_collection/build_entsoe.py.
Usage : python src/data_collection/download_entsoe.py forecasts|gen|tx [zone ...]
Cache des réponses brutes : data/raw/entsoe/http/ (une requête n'est jamais refaite)."""
import collections
import io
import os
import sys
import time
import zipfile
import hashlib
import pickle
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import threading
import concurrent.futures as cf
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
API = 'https://web-api.tp.entsoe.eu/api'
RAW = os.path.join(ROOT, 'data', 'raw', 'entsoe')
OUT = os.path.join(ROOT, 'data', 'entsoe')
START, END = pd.Timestamp('2018-09-01', tz='UTC'), pd.Timestamp('2026-11-01', tz='UTC')
EIC = {'DE': '10Y1001A1001A82H', 'FR': '10YFR-RTE------C', 'NL': '10YNL----------L', 'BE': '10YBE----------2',
       'AT': '10YAT-APG------L', 'CH': '10YCH-SWISSGRIDZ', 'PL': '10YPL-AREA-----S', 'CZ': '10YCZ-CEPS-----N',
       'DK1': '10YDK-1--------W', 'DK2': '10YDK-2--------M', 'SE4': '10Y1001A1001A47J', 'NO2': '10YNO-2--------T',
       'ES': '10YES-REE------0', 'ITN': '10Y1001A1001A73I'}
FC_EXTRA = {'DE': ['AT', 'CH', 'PL', 'CZ', 'DK1'], 'FR': ['CH', 'ITN']}   # en plus des 3 voisins d'energy-charts (epf.FC_NEIGHBORS)
N_REQ = [0, 0]   # requêtes envoyées, réponses lues dans le cache
BORDERS = {'DE': ['FR', 'NL', 'BE', 'AT', 'CH', 'PL', 'CZ', 'DK1', 'DK2', 'SE4', 'NO2'], 'FR': ['DE', 'BE', 'ES', 'ITN', 'CH']}


T0 = time.time()
_LOCK, _LAST = threading.Lock(), [0.0]
# requêtes en parallèle : l'API met souvent plusieurs secondes à répondre, d'où beaucoup de fils ; le débit total
# reste sous 400 requêtes par minute grâce à _throttle
WORKERS = int(os.environ.get('ENTSOE_WORKERS', 12))


def _throttle(gap=float(os.environ.get("ENTSOE_GAP", 0.2))):
    """Espace les départs de requêtes d'au moins `gap` secondes, tous fils confondus."""
    with _LOCK:
        wait = _LAST[0] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.time()


def eta(done, total, since=None):
    """Temps écoulé et estimation du temps restant. `since` = (instant, nombre fait) à partir duquel mesurer le rythme,
    pour ne pas compter la relecture du cache (instantanée) dans le rythme ; par défaut, le début de l'étape."""
    el = time.time() - T0
    t0, d0 = since or (T0, 0)
    left = (time.time() - t0) / (done - d0) * (total - done) if done > d0 else float('nan')
    f = lambda s: '?' if s != s else f'{int(s // 3600)}h{int(s % 3600 // 60):02d}'
    return f'[{done}/{total}, écoulé {f(el)}, reste environ {f(left)}]'


def _key():
    k = os.environ.get('ENTSOE_KEY')
    if not k:
        with open(os.path.join(ROOT, 'transparency_key.txt')) as f:
            k = f.read().strip()
    return k


class Forbidden(Exception):
    """Requête toujours refusée par le pare-feu de l'API."""


class Rejected(Exception):
    """Requête refusée par l'API avec un message d'erreur (code 400 autre que « aucune donnée »)."""


def get(**params):
    """Une requête (mise en cache). Retourne la liste des documents XML (contenu d'un zip ou XML seul), [] si aucune donnée."""
    tag = hashlib.sha1('&'.join(f'{k}={v}' for k, v in sorted(params.items())).encode()).hexdigest()
    path = os.path.join(RAW, 'http', tag)
    if not os.path.exists(path):
        N_REQ[0] += 1
        if N_REQ[0] % 50 == 0:
            print(f'  ... {N_REQ[0]} requêtes envoyées ({N_REQ[1]} lues dans le cache)', flush=True)
        for attempt in range(10):   # 429 / erreur serveur / réseau : on attend et on réessaie
            _throttle()
            try:
                r = requests.get(API, params={'securityToken': _key(), **params}, timeout=300)
                code = r.status_code
            except requests.RequestException as e:   # coupure réseau, délai dépassé
                code = type(e).__name__
            if code in (200, 400):
                break
            if code == 403 and attempt >= 1:
                # pare-feu Azure d'ENTSO-E : certaines requêtes sont toujours refusées (identifiant d'annonce contenant
                # « -- », pris pour une injection SQL) ; inutile d'insister
                raise Forbidden(str(params))
            wait = 30 if code == 403 else 600 if code == 429 else min(60 * (attempt + 1), 300)
            if code == 429:   # limite de débit dépassée : ENTSO-E bloque la clé 10 min ; on suspend tous les fils
                with _LOCK:
                    _LAST[0] = max(_LAST[0], time.time() + wait)
            print(f'  code {code}, nouvel essai dans {wait} s', flush=True)
            time.sleep(wait)
        else:   # message sans l'URL, qui contient le jeton
            raise RuntimeError(f'échec après 10 essais : {params} (code {code})')
        if r.status_code == 400 and b'No matching data' not in r.content:
            reason = re.findall(r'<text>(.*?)</text>', r.text, re.S)
            raise Rejected(f'{params} : {reason or r.text[:300]}')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(b'' if r.status_code == 400 else r.content)
    else:
        N_REQ[1] += 1
    with open(path, 'rb') as f:
        data = f.read()
    if not data:
        return []
    if data[:2] == b'PK':
        z = zipfile.ZipFile(io.BytesIO(data))
        return [z.read(n) for n in z.namelist()]
    if b'Acknowledgement_MarketDocument' in data[:500]:   # réponse « aucune donnée » parfois renvoyée avec le code 200
        if b'No matching data' in data:
            return []
        raise RuntimeError(data[:800].decode(errors='replace'))
    return [data]


def _t(s):
    return pd.Timestamp(s).tz_convert('UTC') if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz='UTC')


def _fmt(t):
    return t.strftime('%Y%m%d%H%M')


def _txt(el, path):
    x = el.find(path)
    return None if x is None else x.text


def _points(period):
    """Points d'une période -> (début, fin, pas, série valeur au début de chaque point)."""
    start, end = _t(_txt(period, '{*}timeInterval/{*}start')), _t(_txt(period, '{*}timeInterval/{*}end'))
    step = pd.Timedelta(_txt(period, '{*}resolution').replace('PT', '').lower().replace('m', 'min'))
    pos = np.array([int(_txt(p, '{*}position')) for p in period.findall('{*}Point')])
    q = np.array([float(_txt(p, '{*}quantity')) for p in period.findall('{*}Point')])
    return start, end, step, pd.Series(q, index=start + (pos - 1) * step).sort_index()


def _segments(period):
    """Points d'une période -> [(début, fin, valeur)] ; gère les courbes à pas fixe (A01) et à blocs (A03 : un point vaut
    jusqu'au point suivant)."""
    start, end, step, s = _points(period)
    ends = list(s.index[1:]) + [end]
    return [(a, min(b, end), q) for a, b, q in zip(s.index, ends, s.values)]


# ---------- prévisions (charge A65, éolien et solaire A69) ----------

def _gl_series(docs, psr_filter=None):
    """Documents de prévision -> série horaire UTC (moyenne des pas de 15/30/60 min), éventuellement filtrée par filière."""
    parts = []
    for d in docs:
        root = ET.fromstring(d)
        for ts in root.findall('{*}TimeSeries'):
            psr = _txt(ts, '{*}MktPSRType/{*}psrType')
            if psr_filter and psr not in psr_filter:
                continue
            for per in ts.findall('{*}Period'):
                start, end, step, s = _points(per)
                full = pd.date_range(start, end, freq=step, inclusive='left')
                parts.append(s.reindex(full).ffill())   # courbe à blocs (A03) : la valeur tient jusqu'au point suivant
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep='last')].sort_index()
    return s.resample('h').mean()


def forecasts(zones):
    os.makedirs(OUT, exist_ok=True)
    global T0
    T0 = time.time()
    for k, z in enumerate(zones):
        print(f'=== prévisions {z} {eta(k, len(zones))}', flush=True)
        cols = {}
        years = [(max(START, pd.Timestamp(f'{y}-01-01', tz='UTC')), min(END, pd.Timestamp(f'{y + 1}-01-01', tz='UTC')))
                 for y in range(START.year, END.year + 1)]
        for name in ('load', 'wind', 'solar'):
            parts = []
            for a, b in years:
                if name == 'load':
                    parts.append(_gl_series(get(documentType='A65', processType='A01', outBiddingZone_Domain=EIC[z],
                                                periodStart=_fmt(a), periodEnd=_fmt(b))))
                    print(f'{z} {name} {a.year} : {parts[-1].notna().sum()} h', flush=True)
                    continue
                docs = get(documentType='A69', processType='A01', in_Domain=EIC[z], periodStart=_fmt(a), periodEnd=_fmt(b))
                if name == 'solar':
                    parts.append(_gl_series(docs, ['B16']))
                else:   # terrestre + en mer : chaque filière est convertie en horaire séparément, puis sommée
                    parts.append(pd.concat([_gl_series(docs, [p]) for p in ('B18', 'B19')], axis=1).sum(axis=1, min_count=1))
                print(f'{z} {name} {a.year} : {parts[-1].notna().sum()} h', flush=True)
            s = pd.concat(parts)
            cols[name] = s[~s.index.duplicated(keep='last')]
            print(z, name, len(cols[name]), 'h', f'{cols[name].isna().mean():.1%} manquants', flush=True)
        pd.DataFrame(cols).to_csv(os.path.join(OUT, f'fc_{z}.csv'))


# ---------- indisponibilités (A80 centrales, A78 lignes) et leurs versions ----------

def _outage(doc, kind):
    """Une version d'une annonce d'indisponibilité -> dict (identifiant, version, date de publication, statut, segments)."""
    root = ET.fromstring(doc)
    st = root.find('{*}docStatus/{*}value')
    v = {'mrid': _txt(root, '{*}mRID'), 'rev': int(_txt(root, '{*}revisionNumber')),
         'created': _t(_txt(root, '{*}createdDateTime')), 'status': None if st is None else st.text,
         'start': _t(_txt(root, '{*}unavailability_Time_Period.timeInterval/{*}start')),
         'end': _t(_txt(root, '{*}unavailability_Time_Period.timeInterval/{*}end')), 'units': []}
    for ts in root.findall('{*}TimeSeries'):
        if kind == 'gen':
            u = {'psr': _txt(ts, '{*}production_RegisteredResource.pSRType.psrType'),
                 'name': _txt(ts, '{*}production_RegisteredResource.pSRType.powerSystemResources.name'),
                 'nominal': float(_txt(ts, '{*}production_RegisteredResource.pSRType.powerSystemResources.nominalP') or 'nan'),
                 'business': _txt(ts, '{*}businessType')}
        else:
            u = {'in': _txt(ts, '{*}in_Domain.mRID'), 'out': _txt(ts, '{*}out_Domain.mRID'),
                 'assets': [_txt(a, '{*}mRID') for a in ts.findall('{*}Asset_RegisteredResource')], 'business': _txt(ts, '{*}businessType')}
        u['segments'] = [s for per in ts.findall('{*}Available_Period') for s in _segments(per)]
        v['units'].append(u)
    return v


def _months():
    t = START
    while t < END:
        n = min(t + pd.DateOffset(months=1), END)
        yield t, n
        t = n


def _paged(**params):
    """Requête paginée (200 documents au plus par réponse, décalage jusqu'à 4800)."""
    docs = []
    for off in range(0, 5000, 200):
        page = get(offset=off, **params)
        docs += page
        if len(page) < 200:
            break
    return docs


def outages(kind, zone):
    """Toutes les versions des annonces d'une zone. 1) requêtes mensuelles (dernière version de chaque annonce) ;
    2) pour chaque annonce révisée, requête par identifiant (toutes les versions), fenêtre d'un an centrée sur l'annonce,
    puis l'année précédente et la suivante si des versions manquent encore."""
    global T0
    T0, months = time.time(), list(_months())
    if kind == 'gen':
        queries = [dict(documentType='A80', biddingZone_Domain=EIC[zone])]
    else:
        queries = [dict(documentType='A78', in_Domain=EIC[x], out_Domain=EIC[y]) for n in BORDERS[zone] for x, y in ((zone, n), (n, zone))]
    jobs = [(a, b, q) for a, b in months for q in queries]
    latest = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for k, (q, docs) in enumerate(ex.map(lambda j: (j[2], _paged(periodStart=_fmt(j[0]), periodEnd=_fmt(j[1]), **j[2])), jobs)):
            for d in docs:
                v = _outage(d, kind)
                if v['mrid'] not in latest or v['rev'] > latest[v['mrid']]['rev']:
                    latest[v['mrid']] = {**v, 'query': q}
            if (k + 1) % len(queries) == 0:
                print(kind, zone, jobs[k][0].date(), len(latest), 'annonces', eta(k + 1, len(jobs)), flush=True)

    blocked = []

    def history(item):
        m, v = item
        found = {v['rev']: v}
        if v['rev'] > 1:
            mid = v['start'] + (min(v['end'], v['start'] + pd.Timedelta(days=3650)) - v['start']) / 2
            try:
                for shift in (0, -1, 1, -2):
                    a = mid - pd.Timedelta(days=182) + pd.Timedelta(days=365 * shift)
                    for d in _paged(periodStart=_fmt(a), periodEnd=_fmt(a + pd.Timedelta(days=364)), mRID=m, **v['query']):
                        w = _outage(d, kind)
                        found[w['rev']] = w
                    if len(found) >= v['rev']:
                        break
            except (Forbidden, Rejected) as e:   # historique inaccessible : seule la dernière version est gardée (valable après sa publication)
                if isinstance(e, Rejected):
                    print("  historique refusé par l'API :", e, flush=True)
                blocked.append(m)
        return m, [found[r] for r in sorted(found)]

    T0, versions = time.time(), {}
    revised = sum(v['rev'] > 1 for v in latest.values())
    print(f'{kind} {zone} : {len(latest)} annonces, dont {revised} révisées (une requête ou plus chacune)', flush=True)
    # rythme mesuré sur les 10 derniers points d'avancement : la relecture du cache (instantanée) au redémarrage
    # ne fausse ainsi l'estimation que pendant les premiers points
    marks = collections.deque(maxlen=10)
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for i, (m, vs) in enumerate(ex.map(history, latest.items())):
            versions[m] = vs
            if i % 200 == 0:
                marks.append((time.time(), i + 1, N_REQ[0]))
                t0, i0, n0 = marks[0]
                rate = (N_REQ[0] - n0) / max(time.time() - t0, 1) * 60
                print(f'{kind} {zone} historique des versions : {sum(map(len, versions.values()))} versions, {len(blocked)} refusées, '
                      f'{rate:.0f} requêtes/min', eta(i + 1, len(latest), (t0, i0)), flush=True)
    miss = sum(v['rev'] - len(versions[m]) for m, v in latest.items())
    print(kind, zone, len(latest), 'annonces,', sum(map(len, versions.values())), 'versions,', miss, 'versions introuvables,',
          len(blocked), "annonces dont l'historique est refusé par le pare-feu (dernière version seule)", flush=True)
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, f'versions_{kind}_{zone}.pkl'), 'wb') as f:
        pickle.dump(versions, f)


if __name__ == '__main__':
    what, zones = sys.argv[1], sys.argv[2:] or ['DE', 'FR']
    if what == 'forecasts':
        forecasts(zones if sys.argv[2:] else sorted({z for v in FC_EXTRA.values() for z in v}))
    else:
        for z in zones:
            outages(what, z)
