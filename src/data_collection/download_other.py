"""Sources hors energy-charts / ENTSO-E (tour « autres données »).
- imrp   : prix day-ahead britannique (IMRP de la LCCC = enchères horaires N2EX + EPEX GB), API CKAN sans clé
           -> data/other/gb_imrp.csv (horaire UTC, £/MWh)
- school : vacances scolaires DE (par Land) et FR (par région), OpenHolidays API sans clé
           -> data/other/school.csv (journalier, part de la population en vacances)
- agsi   : stocks de gaz DE, FR, UE (GIE AGSI+, clé personnelle dans agsi_key*.txt, jamais versionnée)
           -> data/other/agsi.csv (journalier, daté du jour gazier)
- rivers : débits moyens journaliers (Hub'Eau, Schapi, sans clé) près des centrales nucléaires et sur le Rhin
           -> data/other/rivers.csv (journalier, m3/s)
Cache brut : data/raw/other/<source>/ (une requête n'est jamais refaite).
Usage : python -u src/data_collection/download_other.py [imrp] [school] [agsi] [rivers]   (sans argument : tout)"""
import glob
import json
import os
import sys
import time
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
RAW = os.path.join(ROOT, 'data', 'raw', 'other')
OUT = os.path.join(ROOT, 'data', 'other')
START, END = '2017-12-01', '2026-11-01'
T0 = time.time()

# Population (millions, 2022) : pondération des vacances scolaires
POP_DE = dict(BW=11.3, BY=13.4, BE=3.8, BB=2.6, HB=0.7, HH=1.9, HE=6.4, MV=1.6, NI=8.1, NW=18.1, RP=4.2, SL=1.0, SN=4.1,
              ST=2.2, SH=2.95, TH=2.1)
POP_FR = dict(AR=8.1, BF=2.8, BT=3.4, CO=0.35, CV=2.6, GE=5.6, HF=6.0, IF=12.3, NA=6.0, NO=3.3, OC=6.0, PC=5.1, PL=3.9)   # métropole
ZONES_FR = dict(ZA=['AR', 'BF', 'NA'], ZB=['BT', 'CV', 'GE', 'HF', 'NO', 'PC', 'PL'], ZC=['IF', 'OC'])   # zones depuis 2016
# Stations Hub'Eau : fleuves de refroidissement des centrales (Bugey..Tricastin, Belleville/Dampierre, Golfech, Cattenom, Chooz)
# et Rhin (navigation des barges de charbon vers les centrales allemandes)
RIVERS = {'rhone': 'V720001002', 'loire': 'K418001010', 'garonne': 'O614001001', 'moselle': 'A850061001',
          'meuse': 'B720000002', 'rhin': 'A302009050'}


def log(msg, i=None, n=None):
    el = time.time() - T0
    eta = f', reste environ {int(el / i * (n - i))} s' if i and n else ''
    print(f'[{int(el // 60)} min {int(el % 60):02d} s{eta}] {msg}', flush=True)


def cached(source, name, url, params=None, headers=None):
    """GET mis en cache (JSON brut), 5 essais."""
    path = os.path.join(RAW, source, f'{name}.json')
    if not os.path.exists(path):
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, headers={'User-Agent': 'Mozilla/5.0', **(headers or {})}, timeout=120)
                if r.status_code in (200, 206):
                    break
                log(f'  {name} : code {r.status_code}, nouvel essai')
            except requests.RequestException as e:
                log(f'  {name} : {e}, nouvel essai')
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(r.text)
        time.sleep(0.3)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def imrp():
    url = 'https://dp.lowcarboncontracts.uk/api/3/action/datastore_search'
    rid, size, rows, k = 'd0e58993-d8b2-4ab5-90e0-518b1e7b2f1e', 20000, [], 0
    total = cached('imrp', 'total', url, dict(resource_id=rid, limit=1))['result']['total']
    n = -(-total // size)
    while k * size < total:
        rows += cached('imrp', f'page{k:03d}', url, dict(resource_id=rid, limit=size, offset=k * size, sort='_id asc'))['result']['records']
        k += 1
        log(f'IMRP : {len(rows)}/{total} lignes', k, n)
    df = pd.DataFrame(rows)
    df['date'] = pd.to_datetime(df['IMRP_Date'].str[:10])
    df['p'] = df['Settlement_Period'].astype(int)
    df['v'] = pd.to_numeric(df['IMRP_Amount'], errors='coerce')
    # Périodes en heure locale britannique à partir de 00:00 : 48 (ou 46/50) demi-heures, puis 24 (23/25) heures selon l'époque.
    # Heure UTC = minuit local du jour converti en UTC + (p - 1) pas ; les jours de changement d'heure sont ainsi corrects.
    n_per = df.groupby('date')['p'].transform('max')
    step = pd.to_timedelta(n_per.map(lambda m: 30 if m > 25 else 60), unit='min')
    midnight = df['date'].dt.tz_localize('Europe/London').dt.tz_convert('UTC').dt.tz_localize(None)
    df['utc'] = midnight + (df['p'] - 1) * step
    s = df.groupby(df['utc'].dt.floor('h'))['v'].mean().rename('GB').sort_index()
    s = s.loc[START:]
    s.to_frame().to_csv(os.path.join(OUT, 'gb_imrp.csv'))
    log(f'gb_imrp.csv : {len(s)} heures, du {s.index[0]} au {s.index[-1]}, {s.isna().mean():.1%} manquantes')


def school():
    days = pd.date_range(START, '2027-08-31')
    out = {}
    for cc, pop in (('DE', POP_DE), ('FR', POP_FR)):
        on = pd.DataFrame(0.0, index=days, columns=list(pop))
        years = range(int(START[:4]), 2028)
        for i, y in enumerate(years):
            data = cached('school', f'{cc}_{y}', 'https://openholidaysapi.org/SchoolHolidays',
                          dict(countryIsoCode=cc, languageIsoCode=cc, validFrom=f'{y}-01-01', validTo=f'{y}-12-31'))
            for h in data:
                if h.get('nationwide'):
                    regs = list(pop)
                else:   # codes 'DE-BY', 'FR-IF', 'FR-AR-LY' (académie) ou 'FR-ZA' (zone) -> régions
                    regs = set()
                    for s in h.get('subdivisions', []):
                        r = s['code'].split('-')[1]
                        regs.update(ZONES_FR.get(r, [r]))
                    regs = [r for r in regs if r in pop]
                on.loc[h['startDate']:h['endDate'], regs] = 1.0
            log(f'vacances {cc} {y} : {len(data)} périodes', i + 1, len(years))
        w = pd.Series(pop) / sum(pop.values())
        out[f'school_{cc}'] = on @ w
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(OUT, 'school.csv'))
    log(f'school.csv : {len(df)} jours, part moyenne en vacances DE {df.school_DE.mean():.2f}, FR {df.school_FR.mean():.2f}')


def agsi():
    keys = glob.glob(os.path.join(ROOT, 'agsi_key*.txt'))
    if not keys:
        sys.exit('clé AGSI absente (agsi_key.txt à la racine du projet)')
    key = open(keys[0]).read().strip()
    frames = []
    for j, (lab, params) in enumerate((('DE', dict(country='DE')), ('FR', dict(country='FR')), ('EU', dict(type='eu')))):
        rows, page, last = [], 1, 1
        while page <= last:
            # le nom du cache ne contient pas la clé ; la clé n'est jamais écrite sur le disque ailleurs que dans son fichier
            d = cached('agsi', f'{lab}_p{page:02d}', 'https://agsi.gie.eu/api',
                       dict(**params, **{'from': START, 'to': END, 'size': 300, 'page': page}), headers={'x-key': key})
            rows += d['data']
            last = d['last_page']
            log(f'AGSI {lab} : page {page}/{last}, {len(rows)} jours', j * 12 + page, 36)
            page += 1
        f = pd.DataFrame(rows).set_index('gasDayStart').sort_index()
        f.index = pd.to_datetime(f.index)
        f = f[['full', 'gasInStorage', 'injection', 'withdrawal']].apply(pd.to_numeric, errors='coerce')
        frames.append(pd.DataFrame({f'full_{lab}': f['full'], f'netwd_{lab}': f['withdrawal'] - f['injection']}))
    df = pd.concat(frames, axis=1)
    df.to_csv(os.path.join(OUT, 'agsi.csv'))
    log(f'agsi.csv : {len(df)} jours gaziers, du {df.index[0].date()} au {df.index[-1].date()}, {df.isna().any(axis=1).mean():.1%} jours incomplets')


def rivers():
    cols = {}
    for i, (name, code) in enumerate(RIVERS.items()):
        d = cached('rivers', code, 'https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab',
                   dict(code_entite=code, grandeur_hydro_elab='QmnJ', date_debut_obs_elab=START, date_fin_obs_elab=END, size=20000))
        s = pd.Series({r['date_obs_elab']: r['resultat_obs_elab'] / 1000 for r in d['data']}, dtype=float)   # l/s -> m3/s
        s.index = pd.to_datetime(s.index)
        cols[name] = s.sort_index()
        log(f'débit {name} ({code}) : {len(s)} jours, du {s.index.min().date()} au {s.index.max().date()}', i + 1, len(RIVERS))
    df = pd.DataFrame(cols)
    df.to_csv(os.path.join(OUT, 'rivers.csv'))
    log(f'rivers.csv : {len(df)} jours ; part manquante par station : {df.isna().mean().round(3).to_dict()}')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ['imrp', 'school', 'agsi', 'rivers']
    for k, name in enumerate(todo):
        log(f'=== {name} ({k + 1}/{len(todo)})')
        globals()[name]()
    log('terminé')
