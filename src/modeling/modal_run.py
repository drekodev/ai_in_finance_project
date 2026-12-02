"""Calcul distribué sur Modal : chaque jour du LEAR (et chaque semaine du DNN) est indépendant, on répartit les jours sur des conteneurs.
Usage : modal run src/modeling/modal_run.py --market DE_recent --end 2023-06-30 --model lear+neighbors --windows 1092
        modal run src/modeling/modal_run.py --market DE_recent --end 2023-06-30 --model lear,lear+all,dnn --days 1092 --out protocol
--model : un ou plusieurs modèles séparés par des virgules (lear, lear+<groupes>, dnn, dnn+<groupes> ; voir epf.GROUPS).
--days : nombre de derniers jours prévus (728 = test seul ; 1092 = 364 jours de validation + 728 de test).
Résultat écrit localement dans results/[<out>/]<marché>_<fin>_<modèle>.csv (même format que epf.py). Pour le LEAR,
les colonnes <fenêtre>_c<marge> donnent la prévision avec chaque marge du garde-fou (CLIPS) ; <fenêtre> = marge 1."""
import os
import modal

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet
CLIPS = {'c0.5': 0.5, 'c1': 1.0, 'c2': 2.0, 'cinf': float('inf')}   # marges candidates du garde-fou, choisies en validation
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'lightgbm==4.7.0')
         .add_local_dir(os.path.join(ROOT, 'src'), '/root/proj/src', ignore=['__pycache__'])
         .add_local_dir(os.path.join(ROOT, 'data'), '/root/proj/data', ignore=['raw', 'raw/**']))   # cache brut en cours d'écriture
app = modal.App('epf-lear', image=image)


def _prepare(market, end, extra, n_days):
    """Matrices du modèle, gardées en mémoire du conteneur (réutilisé d'une tâche à l'autre)."""
    import sys
    import warnings
    warnings.filterwarnings('ignore')
    sys.path.insert(0, '/root/proj/src/modeling')
    import epf
    epf.END = end
    key = (market, end, extra, n_days)
    if getattr(epf, '_cache_key', None) != key:
        epf._cache = epf.prepare_lear(market, extra, n_days)
        epf._cache_key = key
    return epf, epf._cache


@app.function(cpu=2, timeout=3600)
def chunk(market, end, extra, window, days, n_days):
    epf, (_, X, D, Y, _) = _prepare(market, end, extra, n_days)
    res = []
    for t in days:
        out, lo, hi, sy = epf.lear_raw(X, D, Y, t, window, epf.gap(market))
        res.append((t, {c: epf.bound(out, lo, hi, sy, m).tolist() for c, m in CLIPS.items()}))
    return window, res


@app.function(cpu=4, timeout=3600)
def dnn_chunk(market, end, extra, start, stop, n_days):
    epf, (_, X, D, Y, _) = _prepare(market, end, extra, n_days)
    return start, epf.dnn_block(X, D, Y, start, stop, gap=epf.gap(market)).tolist()


@app.function(cpu=8, timeout=3600)
def tree_chunk(market, end, extra, kind, start, stop, n_days):
    """Arbres (gbm, gbmsq et ses réglages, rf) : un réentraînement hebdomadaire, comme epf.run_protocol."""
    epf, (_, X, D, Y, _) = _prepare(market, end, extra, n_days)
    return start, epf.NONLINEAR[kind](X, D, Y, start, stop, gap=epf.gap(market)).tolist()


@app.local_entrypoint()
def main(market: str, end: str, model: str = 'lear', windows: str = '56,84,1092,1456', chunk_size: int = 7,
         days: int = 728, out: str = '', part: str = ''):
    """--part val|test : protocole validation/test (mêmes fichiers que `epf.py protocol`, results/protocol/<...>_<part>.csv) ;
    --days et --out sont alors ignorés. Les modèles déjà présents sont sautés."""
    if part:
        return main_protocol(market, end, model, chunk_size, part)
    import sys
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src', 'modeling'))
    import epf
    epf.END = end
    ws = [int(w) for w in windows.split(',')]
    models = model.split(',')
    calls = {}
    for mdl in models:   # toutes les tâches de tous les modèles sont lancées en même temps
        extra = mdl.split('+', 1)[1] if '+' in mdl else None
        tests = epf.prepare_lear(market, extra, days)[4]
        if mdl.startswith('dnn'):
            jobs = [(market, end, extra, s, min(s + 7, tests[-1] + 1), days) for s in tests[::7]]
            calls[mdl] = (tests, None, dnn_chunk.starmap, jobs)
        else:
            jobs = [(market, end, extra, w, tests[i:i + chunk_size], days) for w in ws for i in range(0, len(tests), chunk_size)]
            calls[mdl] = (tests, None, chunk.starmap, jobs)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(len(calls)) as ex:
        futs = {mdl: ex.submit(lambda c: list(c[2](c[3], order_outputs=False)), c) for mdl, c in calls.items()}
        for mdl, fut in futs.items():
            tests = calls[mdl][0]
            index = epf.load(market).index[-days * 24:]
            if mdl.startswith('dnn'):
                parts = dict(fut.result())
                pred = np.concatenate([np.array(parts[s]).ravel() for s in tests[::7]])
                res = pd.DataFrame({'Ensemble': pred}, index=index)
            else:
                cols = {}
                for w, part in fut.result():
                    for t, p in part:
                        for c, v in p.items():
                            cols.setdefault(f'{w}_{c}', {})[t] = v
                res = pd.DataFrame({k: np.concatenate([v[t] for t in tests]) for k, v in cols.items()}, index=index)
                for c in CLIPS:
                    res[f'Ensemble_{c}'] = res[[f'{w}_{c}' for w in ws]].mean(axis=1)
                for w in ws:
                    res[str(w)] = res[f'{w}_c1']
                res['Ensemble'] = res['Ensemble_c1']
            path = os.path.join(ROOT, 'results', out, f'{market}_{end}_{mdl}.csv')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            res.to_csv(path)
            print('saved', path, flush=True)


def main_protocol(market, end, model, chunk_size, part):
    """Même calcul que epf.run_protocol, réparti sur Modal ; chaque modèle est enregistré dès qu'il est terminé."""
    import sys
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src', 'modeling'))
    import epf
    epf.END = end
    n_days = epf.VAL_DAYS + epf.TEST_DAYS
    for mdl in model.split(','):
        path = epf.protocol_path(market, mdl, part)
        if os.path.exists(path):
            print('exists', path, flush=True)
            continue
        extra = mdl.split('+', 1)[1] if '+' in mdl else None
        df, _, _, _, tests = epf.prepare_lear(market, extra, n_days)
        days = epf.protocol_days(tests, part)
        index = epf._index(df, tests, days)
        if mdl.split('+')[0] in epf.NONLINEAR:   # DNN et arbres : réentraînés chaque semaine
            kind = mdl.split('+')[0]
            if kind == 'dnn':
                parts = dict(dnn_chunk.starmap([(market, end, extra, s, min(s + 7, days[-1] + 1), n_days) for s in days[::7]],
                                               order_outputs=False))
            else:
                parts = dict(tree_chunk.starmap([(market, end, extra, kind, s, min(s + 7, days[-1] + 1), n_days) for s in days[::7]],
                                                order_outputs=False))
            res = pd.DataFrame({'Ensemble': np.concatenate([np.array(parts[s]).ravel() for s in days[::7]])}, index=index)
        else:
            jobs = [(market, end, extra, w, days[i:i + chunk_size], n_days) for w in epf.WINDOWS for i in range(0, len(days), chunk_size)]
            cols = {}
            for w, chunk_res in chunk.starmap(jobs, order_outputs=False):
                for t, p in chunk_res:
                    for c, v in p.items():
                        cols.setdefault(f'{w}_{c}', {})[t] = v
            res = pd.DataFrame({k: np.concatenate([v[t] for t in days]) for k, v in cols.items()}, index=index)
            for c in CLIPS:
                res[f'Ensemble_{c}'] = res[[f'{w}_{c}' for w in epf.WINDOWS]].mean(axis=1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        res.to_csv(path)
        print(market, end, mdl, part, 'saved', path, flush=True)
