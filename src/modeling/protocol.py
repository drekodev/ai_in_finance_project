"""Protocole strict validation / test sur données récentes (partie 3).
Validation = les 364 jours qui précèdent le test : elle sert à TOUS les choix (marge du garde-fou, données retenues,
LEAR final, DNN et fenêtre de la combinaison). Test = 728 jours, calculé seulement pour les modèles retenus.
Usage : python src/modeling/protocol.py select <marché> <fin_test>      -> tableaux de validation + results/protocol/choices_<marché>_<fin>.json
        python src/modeling/protocol.py test <marché> <fin_test> [...]  -> results/protocol/test_metrics.csv
Prévisions : results/protocol/<marché>_<fin>_<modèle>_<val|test>.csv (python src/modeling/epf.py protocol ...). Pour le test, les
fichiers de la partie 2 (results/<marché>_<fin>_<modèle>.csv = marge 1, results/unclipped/ = sans garde-fou) sont réutilisés."""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from evaluate import dm, adaptive_combo, ROOT
import epf

VAL, TEST = epf.VAL_DAYS * 24, epf.TEST_DAYS * 24
OUT = os.path.join(ROOT, 'results', 'protocol')
COMBO_WINDOWS = [0, 7, 14, 28, 56, 91]   # 0 = moyenne simple
NEW = ['coal', 'brent', 'intraday', 'avail+nuke', 'hydro', 'flows', 'calendar', 'fc_neighbors', 'split_res',
       'outages', 'fc_neighbors2', 'outages_tx', 'outages_nb', 'flowbased', 'ch_price', 'gb_price', 'school', 'tso_err', 'agsi',
       'reserves', 'eua_auction', 'tempo']   # ajoutés un par un à LEAR + tout
SWAP = 'neighbors+the+eua'   # proxys TTF/KRBN remplacés par THE/EUA
RECENT_ONLY = {'flowbased'}   # données JAO à partir de 06/2022 : pas testé sur la crise (validation 2020-2021 sans donnée)
MIN_GAIN, MAX_P = 0.005, 0.10   # groupe retenu si la MAE de validation baisse d'au moins 0,5 %, ou si elle baisse avec DM p < 0,10
TREES = ['gbm', 'gbmsq', 'gbmsq_slow', 'gbmsq_deep', 'gbmsq_small', 'gbmsq_short', 'rf']   # modèles d'arbres avec les données retenues


def naives(market, end):
    """Toutes les références naïves sur validation + test (aucune n'utilise d'information postérieure à J-1)."""
    epf.END = end
    df = epf.load(market)
    days, m = epf.daily(df)
    P = m['Price']
    P1 = epf.known(P, m['late']) if 'late' in m else P   # prix de J-1 connus avant l'enchère (jours UTC)
    n = len(P)
    t = np.arange(n - (VAL + TEST) // 24, n)
    lag = lambda k: (P1 if k == 1 else P)[t - k]
    mean1 = P.mean(1)
    mean1k = P1.mean(1)
    ttf = epf._daily_lag(epf._csv('fuels.csv')[['TTF']], days, np.arange(n), 2)[:, 0]
    f = {'Naïf J-1': lag(1), 'Naïf J-7': lag(7),
         'Naïf article (J-7 lun/sam/dim, J-1 sinon)': np.where(np.isin(days[t].dayofweek, [0, 5, 6])[:, None], lag(7), lag(1)),
         'Moyenne (J-1, J-7)': (lag(1) + lag(7)) / 2,
         'Moyenne des 7 derniers jours': np.mean([lag(k) for k in range(1, 8)], axis=0),
         'Médiane J-7, J-14, J-21, J-28': np.median([lag(k) for k in (7, 14, 21, 28)], axis=0),
         # « prix d'avant + inflation » : profil de J-7 décalé de l'évolution du niveau moyen entre J-8 et J-1
         'J-7 + dérive du niveau (J-1 - J-8)': lag(7) + (mean1k[t - 1] - mean1[t - 8])[:, None],
         # même idée avec le prix du gaz (clôtures connues : J-2 contre J-9)
         'J-7 x évolution du gaz TTF': lag(7) * (ttf[t] / ttf[t - 7])[:, None]}
    # Régression autorégressive simple (« expert » de Ziel & Weron) : par heure, MCO sur 1, P(J-1,h), P(J-2,h), P(J-7,h),
    # min/max/moyenne de J-1, indicatrices lundi/samedi/dimanche, recalibrée chaque jour sur les 364 jours précédents.
    dow = days.dayofweek
    Z = lambda d, h: np.column_stack([np.ones(len(d)), P1[d - 1, h], P[d - 2, h], P[d - 7, h], P1[d - 1].min(1), P1[d - 1].max(1),
                                      mean1k[d - 1], dow[d] == 0, dow[d] == 5, dow[d] == 6])
    ar = np.empty((len(t), 24))
    for i, d in enumerate(t):
        tr = np.arange(d - 365, d - 1)   # apprentissage jusqu'à J-2 (le prix de J-1 n'est pas complet avant l'enchère)
        for h in range(24):
            beta = np.linalg.lstsq(Z(tr, h), P[tr, h], rcond=None)[0]
            ar[i, h] = (Z(np.array([d]), h) @ beta)[0]
    f['Régression AR horaire (364 j)'] = ar
    return P[t].ravel(), {k: np.asarray(v, float).ravel() for k, v in f.items()}


def load_part(market, end, model, part):
    """Prévisions d'un modèle sur une partie : {colonne: tableau}, ou None si non calculé."""
    p = os.path.join(OUT, f'{market}_{end}_{model}_{part}.csv')
    if os.path.exists(p):
        df = pd.read_csv(p, index_col=0)
        return {c: df[c].values for c in df.columns}
    if part == 'test':   # fichiers de la partie 2 (728 jours de test, même calcul)
        out = {}
        for sub, col in (('', 'Ensemble_c1'), ('unclipped', 'Ensemble_cinf')):
            q = os.path.join(ROOT, 'results', sub, f'{market}_{end}_{model}.csv')
            if os.path.exists(q):
                out[col] = pd.read_csv(q, index_col=0)['Ensemble'].values
        if model.startswith('dnn') and out:
            out = {'Ensemble': out['Ensemble_c1']}
        return out or None
    return None


def series(market, end, model, clip, part):
    """Prévision retenue (garde-fou `clip` pour le LEAR) sur 'val', 'test' ou 'all' (val + test), ou None."""
    col = 'Ensemble' if not model.startswith('lear') else f'Ensemble_{clip}'
    parts = ['val', 'test'] if part == 'all' else [part]
    out = [(load_part(market, end, model, p) or {}).get(col) for p in parts]
    return None if any(o is None for o in out) else np.concatenate(out)


def models(market, end):
    return sorted({os.path.basename(p)[len(f'{market}_{end}_'):-len('_val.csv')]
                   for p in glob.glob(os.path.join(OUT, f'{market}_{end}_*_val.csv'))})


def mae(real, f):
    return np.abs(real - f).mean()


def combo(real, a, b, window):
    return (a + b) / 2 if window == 0 else adaptive_combo(real, a, b, window, gap=1)   # jours UTC : erreurs connues jusqu'à J-2


def _schedule(q, eff, cycles, hours=1):
    """Programmation dynamique : heures de charge (+1) et de décharge (-1) d'une batterie de 1 MW, de `hours` MWh, qui maximisent
    le gain prévu sum(eff*q[décharge]) - sum(q[charge]). Au plus `cycles` cycles complets (cycles*hours MWh chargés),
    batterie vide au début et à la fin de la journée."""
    n, cap = len(q), cycles * hours
    V = np.full((n + 1, hours + 1, cap + 1), -np.inf)   # V[h, stock, chargé] : meilleur gain à partir de l'heure h
    V[n, 0, :] = 0.0
    for h in range(n - 1, -1, -1):
        V[h] = V[h + 1]   # ne rien faire
        V[h, :-1, :-1] = np.maximum(V[h, :-1, :-1], V[h + 1, 1:, 1:] - q[h])   # charger 1 MWh
        V[h, 1:, :] = np.maximum(V[h, 1:, :], V[h + 1, :-1, :] + eff * q[h])   # décharger 1 MWh
    act, st, c = np.zeros(n), 0, 0
    for h in range(n):
        if st < hours and c < cap and V[h, st, c] == V[h + 1, st + 1, c + 1] - q[h] and V[h, st, c] > V[h + 1, st, c]:
            act[h], st, c = 1, st + 1, c + 1
        elif st > 0 and V[h, st, c] == V[h + 1, st - 1, c] + eff * q[h] and V[h, st, c] > V[h + 1, st, c]:
            act[h], st = -1, st - 1
    return act


def battery(real, f, eff=0.9, cycles=1, hours=1):
    """Valeur économique d'une prévision : une batterie de 1 MW / `hours` MWh fait au plus `cycles` cycles complets par jour.
    Avec la prévision, on choisit les heures de charge et de décharge qui maximisent le gain prévu (aucun cycle
    si aucun n'est rentable d'après la prévision) ; rendement eff sur la décharge, pas de coût d'usure.
    Retourne le gain réalisé (prix réels) en EUR par MW et par jour, en moyenne."""
    R, F = real.reshape(-1, 24), f.reshape(-1, 24)
    gain = []
    for r, q in zip(R, F):
        a = _schedule(q, eff, cycles, hours)
        gain.append(eff * r[a == -1].sum() - r[a == 1].sum())
    return float(np.mean(gain))


def battery_cols(real, f):
    """Gain de la batterie avec la prévision, en % du gain avec les prix réels (prévision parfaite), pour 1, 2 et 3 cycles
    par jour ; et en EUR par MW et par jour pour 1 cycle."""
    out = {'batterie_EUR_jour': battery(real, f)}
    for c in (1, 2, 3):
        out[f'batterie_pct_parfait_{c}c'] = 100 * battery(real, f, cycles=c) / battery(real, real, cycles=c)
    return out


def combo_n(real, preds, window):
    """Combinaison de plusieurs modèles : poids inverses de la MAE par heure sur les `window` jours qui finissent à J-2
    (erreurs connues au moment de la prévision, jours UTC) ; moyenne simple au départ, ou partout si window = 0."""
    P = np.stack([p.reshape(-1, 24) for p in preds])
    out = P.mean(0)
    if window:
        E = np.abs(P - real.reshape(-1, 24))
        for d in range(window + 1, P.shape[1]):
            w = 1 / E[:, d - 1 - window:d - 1].mean(1)
            out[d] = (w * P[:, d]).sum(0) / w.sum(0)
    return out.ravel()


def groups(end):
    return [g for g in NEW if not (g in RECENT_ONLY and end < '2024-01-01')]


def data_choice(market, end):
    """Choix du garde-fou et des données, sur la validation : chaque groupe est ajouté seul à LEAR + tout et retenu si la MAE
    baisse d'au moins MIN_GAIN, ou si elle baisse avec un test DM significatif (p < MAX_P). Même règle pour le remplacement
    de TTF et KRBN par THE et EUA."""
    real, nv = naives(market, end)
    rv = real[:VAL]
    ref = 'lear+all'
    lears = ['lear', ref] + [f'{ref}+{g}' for g in groups(end)] + [f'lear+{SWAP}']
    # garde-fou : marge qui minimise la MAE de validation moyenne sur ces LEAR (une marge divergente est éliminée)
    clip_tab = pd.DataFrame({c: {m: mae(rv, series(market, end, m, c, 'val')) for m in lears} for c in epf.CLIPS})
    clip = clip_tab.where(np.isfinite(clip_tab), 1e9).mean().idxmin()
    L = {m: series(market, end, m, clip, 'val') for m in lears}
    val = {m: mae(rv, v) for m, v in L.items()}
    kept_rule = lambda m: val[m] < val[ref] and (val[m] <= (1 - MIN_GAIN) * val[ref] or dm(rv, L[ref], L[m]) < MAX_P)
    kept = [g for g in groups(end) if kept_rule(f'{ref}+{g}')]
    swap = kept_rule(f'lear+{SWAP}')
    selected = '+'.join([SWAP if swap else 'all'] + kept)
    rows = [dict(model=m, MAE_val=val[m], gain_pct=100 * (val[ref] - val[m]) / val[ref],
                 p_vs_lear=np.nan if m == 'lear' else dm(rv, L['lear'], L[m]),
                 p_vs_lear_all=np.nan if m == ref else dm(rv, L[ref], L[m])) for m in lears]
    return dict(real=real, nv=nv, rv=rv, clip=clip, clip_tab=clip_tab, data_tab=pd.DataFrame(rows).set_index('model'), L=L, val=val,
                kept=kept, swap=swap, selected=selected)


def candidates(selected):
    """Modèles non linéaires comparés : mêmes données que le LEAR (base, tout, données retenues)."""
    dnns = ['dnn', 'dnn+all', f'dnn+{selected}']
    trees = ['gbm', 'gbm+all', 'gbmsq', 'gbmsq+all', 'rf+all', *[f'{k}+{selected}' for k in TREES]]
    return dnns, trees


def select(market, end):
    d = data_choice(market, end)
    real, nv, rv, clip, L, val, kept, selected = (d[k] for k in ('real', 'nv', 'rv', 'clip', 'L', 'val', 'kept', 'selected'))
    v = lambda m: series(market, end, m, clip, 'val')
    union = f'lear+{selected}'
    L[union], val[union] = v(union), mae(rv, v(union))
    # LEAR final : le meilleur en validation parmi le LEAR de base, LEAR + tout, les groupes retenus seuls, le remplacement et leur réunion
    pool = ['lear', 'lear+all'] + [f'lear+all+{g}' for g in kept] + ([f'lear+{SWAP}'] if d['swap'] else []) + [union]
    final = min(pool, key=val.get)
    dnns, trees = candidates(selected)
    N = {m: v(m) for m in dnns + trees}
    nl = {m: mae(rv, x) for m, x in N.items()}
    cmb = pd.DataFrame([dict(dnn=m, lear=lk, window=w, MAE_val=mae(rv, combo(rv, x, L[lk], w)))
                        for m, x in N.items() for lk in sorted({final, 'lear+all', 'lear'}) for w in COMBO_WINDOWS])

    def pick(partner, lear):
        q = cmb[(cmb.lear == lear) & ((cmb.dnn == partner) if partner else True)].sort_values('MAE_val').iloc[0]
        return dict(dnn=q.dnn, lear=lear, window=int(q.window)), float(q.MAE_val)
    pair, pair_val = pick(None, final)
    trio = [final, min(dnns, key=nl.get), min(trees, key=nl.get)]
    t3 = pd.DataFrame([dict(window=w, MAE_val=mae(rv, combo_n(rv, [L[final], N[trio[1]], N[trio[2]]], w))) for w in COMBO_WINDOWS])
    b3 = t3.sort_values('MAE_val').iloc[0]
    # modèle final : le meilleur en validation parmi le LEAR final, la paire et le trio
    scores = {'lear': val[final], 'paire': pair_val, 'trio': float(b3.MAE_val)}
    ch = dict(market=market, end=end, clip=clip, kept=kept, swap=SWAP if d['swap'] else None, selected=selected, final_lear=final,
              tree=trio[2], final_combo=pair, current_combo=pick('dnn', 'lear+all')[0], base_combo=pick('dnn', 'lear')[0],
              trio_combo=dict(models=trio, window=int(b3.window)), final_model=min(scores, key=scores.get),
              val_mae=dict(lear=round(val[final], 4), paire=round(pair_val, 4), trio=round(float(b3.MAE_val), 4)))
    print(f'=== {market} {end} : validation ({epf.VAL_DAYS} jours) ===')
    print('MAE de validation par marge du garde-fou\n', d['clip_tab'].round(3).to_string())
    print('\nLEAR (marge', clip, ')\n', d['data_tab'].sort_values('MAE_val').round(4).to_string())
    print('\nNaïfs\n', pd.Series({k: mae(rv, x[:VAL]) for k, x in nv.items()}).round(3).to_string())
    print('\nModèles non linéaires', {k: round(x, 3) for k, x in nl.items()})
    print('\nChoix :', json.dumps(ch, ensure_ascii=False))
    with open(os.path.join(OUT, f'choices_{market}_{end}.json'), 'w', encoding='utf-8') as fh:
        json.dump(ch, fh, ensure_ascii=False, indent=1)
    d['data_tab'].assign(market=market, end=end, clip=clip).to_csv(os.path.join(OUT, f'val_lear_{market}_{end}.csv'))
    pd.DataFrame({'MAE_val': {k: mae(rv, x[:VAL]) for k, x in nv.items()}}).to_csv(os.path.join(OUT, f'val_naives_{market}_{end}.csv'))
    d['clip_tab'].to_csv(os.path.join(OUT, f'val_clip_{market}_{end}.csv'))
    cmb.to_csv(os.path.join(OUT, f'val_combos_{market}_{end}.csv'), index=False)
    t3.assign(models=' + '.join(trio)).to_csv(os.path.join(OUT, f'val_trio_{market}_{end}.csv'), index=False)
    return ch


def test(market, end):
    """Évaluation sur le test, avec les choix figés en validation. Chaque modèle calculé sur le test est rapporté."""
    with open(os.path.join(OUT, f'choices_{market}_{end}.json'), encoding='utf-8') as fh:
        ch = json.load(fh)
    real, nv = naives(market, end)
    f = dict(nv)
    for m in test_models(ch):
        s = series(market, end, m, ch['clip'], 'all')
        if s is not None:
            f[m] = s
    for tag in ('base_combo', 'current_combo', 'final_combo'):
        c = ch.get(tag)
        if c and c['dnn'] in f and c['lear'] in f:
            f[f'{tag}: {c["dnn"]} + {c["lear"]} (fenêtre {c["window"]})'] = combo(real, f[c['dnn']], f[c['lear']], c['window'])
    c = ch.get('trio_combo')
    if c and all(m in f for m in c['models']):
        f[f'trio_combo: {" + ".join(c["models"])} (fenêtre {c["window"]})'] = combo_n(real, [f[m] for m in c['models']], c['window'])
    cur = next((k for k in f if k.startswith('current_combo')), None)
    rt = real[VAL:]
    rows = []
    for k, v in f.items():
        v = v[VAL:]
        r = dict(market=market, end=end, model=k, naive=k in nv, MAE_val=mae(real[:VAL], f[k][:VAL]), MAE_test=mae(rt, v),
                 RMSE_test=np.sqrt(((rt - v) ** 2).mean()), R2_test=1 - ((rt - v) ** 2).sum() / ((rt - rt.mean()) ** 2).sum(),
                 **battery_cols(rt, v), p_vs_lear=np.nan if k == 'lear' else dm(rt, f['lear'][VAL:], v))
        if cur:
            r['p_vs_combo_actuelle'] = np.nan if k == cur else dm(rt, f[cur][VAL:], v)
            r['p_combo_actuelle_meilleure'] = np.nan if k == cur else dm(rt, v, f[cur][VAL:])
        rows.append(r)
    # rôles communs aux périodes (le nom exact du LEAR final ou des partenaires change d'une période à l'autre)
    roles = {k: k for k in nv}
    roles.update({'LEAR de base': 'lear', 'LEAR + tout': 'lear+all', 'LEAR final': ch['final_lear'], 'DNN de base': 'dnn'})
    for tag, name in (('base_combo', 'Combinaison de base (DNN + LEAR)'), ('current_combo', 'Combinaison actuelle (DNN + LEAR + tout)'),
                      ('final_combo', 'Combinaison finale (paire)'), ('trio_combo', 'Combinaison à trois')):
        roles[name] = next((k for k in f if k.startswith(tag + ':')), None)
    if ch.get('final_combo'):
        roles['Partenaire non linéaire de la paire finale'] = ch['final_combo']['dnn']
    if ch.get('trio_combo'):
        roles['DNN du trio'], roles["Modèle d'arbres du trio"] = ch['trio_combo']['models'][1:]
    roles['Modèle final'] = {'lear': roles['LEAR final'], 'paire': roles['Combinaison finale (paire)'], 'trio': roles['Combinaison à trois']}[ch['final_model']]
    roles = {r: f[k][VAL:] for r, k in roles.items() if k in f}
    return pd.DataFrame(rows), rt, roles


def pooled(parts):
    """Résultat global par marché sur les deux tests (2 x 728 jours = 4 ans) et détail par année de test (364 jours).
    parts : [(marché, fin, prix réels du test, {rôle: prévision du test})]."""
    glob_rows, year_rows = [], []
    for market in dict.fromkeys(p[0] for p in parts):
        ps = [p for p in parts if p[0] == market]
        common = [r for r in ps[0][3] if all(r in p[3] for p in ps)]
        rt = np.concatenate([p[2] for p in ps])
        F = {r: np.concatenate([p[3][r] for p in ps]) for r in common}
        for r, v in F.items():
            glob_rows.append(dict(market=market, role=r, MAE_test_4ans=mae(rt, v), RMSE_test_4ans=np.sqrt(((rt - v) ** 2).mean()),
                                  R2_test_4ans=1 - ((rt - v) ** 2).sum() / ((rt - rt.mean()) ** 2).sum(),
                                  **battery_cols(rt, v),
                                  p_vs_lear=np.nan if r == 'LEAR de base' else dm(rt, F['LEAR de base'], v),
                                  p_vs_combo_actuelle=np.nan if r.startswith('Combinaison actuelle') else
                                  dm(rt, F['Combinaison actuelle (DNN + LEAR + tout)'], v)))
        for m, e, real, F1 in ps:
            for y in range(len(real) // (364 * 24)):
                s = slice(y * 364 * 24, (y + 1) * 364 * 24)
                d0 = pd.Timestamp(e) - pd.Timedelta(days=epf.TEST_DAYS - 1 - 364 * y)
                lab = f'{d0:%Y-%m} -> {d0 + pd.Timedelta(days=363):%Y-%m}'
                year_rows += [dict(market=market, annee_test=lab, role=r, MAE=mae(real[s], v[s])) for r, v in F1.items() if r in common]
    return pd.DataFrame(glob_rows), pd.DataFrame(year_rows)


def todo(market, end, stage):
    """Modèles encore à calculer. 'val2' : données retenues réunies, pour le LEAR et les modèles non linéaires ;
    'test' : LEAR de base, LEAR + tout, LEAR final et modèles des combinaisons, d'après les choix figés en validation."""
    if stage == 'val2':
        d = data_choice(market, end)
        dnns, trees = candidates(d['selected'])
        return [m for m in [f"lear+{d['selected']}"] + dnns + trees if series(market, end, m, d['clip'], 'val') is None]
    with open(os.path.join(OUT, f'choices_{market}_{end}.json'), encoding='utf-8') as fh:
        ch = json.load(fh)
    return sorted(m for m in test_models(ch) if series(market, end, m, ch['clip'], 'test') is None)


def test_models(ch):
    ms = {'lear', 'lear+all', 'dnn', ch['final_lear']}
    ms |= {c[k] for c in (ch['final_combo'], ch['current_combo'], ch['base_combo']) for k in ('dnn', 'lear')}
    return ms | set(ch['trio_combo']['models'])


def _choices(market, end):
    with open(os.path.join(OUT, f'choices_{market}_{end}.json'), encoding='utf-8') as fh:
        return json.load(fh)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    if sys.argv[1] == 'select':
        select(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'battery':   # python src/modeling/protocol.py battery -> batterie de 4 heures, test récent, en % du gain parfait
        rows = []
        for m in ('DE_recent', 'FR_recent'):
            rt, roles = test(m, '2026-10-29')[1:]
            for c in (1, 2):
                best = battery(rt, rt, cycles=c, hours=4)
                rows += [dict(market=m, cycles=c, role=r, pct_parfait=100 * battery(rt, v, cycles=c, hours=4) / best) for r, v in roles.items()]
        res = pd.DataFrame(rows)
        res.to_csv(os.path.join(OUT, 'test_batterie_4h.csv'), index=False)
        print(res.round(1).to_string())
    elif sys.argv[1] == 'todo':   # python src/modeling/protocol.py todo <marché> <fin> <val2|test> -> liste séparée par des virgules
        print(','.join(todo(*sys.argv[2:5])))
    else:
        a = sys.argv[2:]
        out = [(m, e, *test(m, e)) for m, e in zip(a[::2], a[1::2])]
        res = pd.concat([o[2] for o in out])
        res.to_csv(os.path.join(OUT, 'test_metrics.csv'), index=False)
        print(res.round(4).to_string())
        by = [dict(market=m, end=e, role=r, MAE=mae(rt, v), RMSE=np.sqrt(((rt - v) ** 2).mean()), R2=1 - ((rt - v) ** 2).sum() / ((rt - rt.mean()) ** 2).sum(),
                   **battery_cols(rt, v), p_vs_lear=np.nan if r == 'LEAR de base' else dm(rt, roles['LEAR de base'], v))
              for m, e, _, rt, roles in out for r, v in roles.items()]
        pd.DataFrame(by).to_csv(os.path.join(OUT, 'test_roles.csv'), index=False)
        g, y = pooled([(m, e, rt, roles) for m, e, _, rt, roles in out])
        g.to_csv(os.path.join(OUT, 'test_global_4ans.csv'), index=False)
        y.to_csv(os.path.join(OUT, 'test_par_annee.csv'), index=False)
        print('\nGlobal sur les deux tests (4 ans)\n', g.round(4).to_string())
        print('\nMAE par année de test\n', y.pivot_table(index=['market', 'role'], columns='annee_test', values='MAE').round(3).to_string())
