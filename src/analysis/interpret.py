"""Interprétation des modèles retenus, par groupe de données.
- LightGBM : contributions SHAP exactes des arbres (predict(pred_contrib=True)), moyenne des |SHAP| sommée par groupe.
- LEAR : 24 LASSO (fenêtre 1456 jours) -> importance par permutation de chaque groupe (hausse de la MAE de test quand les
  jours du groupe sont mélangés) et part des variables retenues (coefficient non nul).
Un seul ajustement par modèle, sur les jours qui précèdent le test ; les contributions SHAP sont calculées sur les jours
de test (lecture descriptive, après l'évaluation finale : aucun choix n'en dépend).
Usage : python src/analysis/interpret.py <marché> <fin_test> <modèle_lear> <modèle_gbm>"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'modeling'))   # epf, evaluate et protocol
import epf
from evaluate import ROOT

RES = 'éolien et solaire prévus (total J, J-1, J-7 ; éolien seul J)'
BASE = ['prix passés (J-1, J-2, J-3, J-7)'] * 4 + ['charge prévue (J, J-1, J-7)'] * 3 + ['éolien + solaire prévus (J, J-1, J-7)'] * 3


def column_groups(market, extra):
    """Nom du groupe de chaque colonne de X (24 colonnes par bloc de base, puis largeur de chaque groupe ajouté)."""
    names = [g for g in BASE for _ in range(24)]
    if extra:
        df = epf.load(market)
        days, m = epf.daily(df)
        idx = epf.features(days, m)[0]
        for g in epf.groups(extra):
            names += [g] * epf.additional(df, days, idx, g, market).shape[1]
    return [RES if n in ('split_res', BASE[-1]) else n for n in names]   # éolien seul et éolien + solaire : un seul groupe


def model_data(model):
    return model.split('+', 1)[1] if '+' in model else None


def lear_importance(market, end, model, window=1456, repeats=3):
    """Importance par permutation : 24 LASSO ajustés une fois sur les `window` jours avant le test, puis prévision des jours
    de test en mélangeant les jours d'un groupe de variables (toutes ses colonnes ensemble). Importance = hausse de la MAE.
    Les coefficients ne sont pas utilisables directement : l'éolien seul (split_res) et éolien + solaire (Exog2) sont
    identiques la nuit, et le LASSO leur donne alors des coefficients énormes de signes opposés qui s'annulent."""
    epf.END = end
    df, X, D, Y, tests = epf.prepare_lear(market, model_data(model))
    t = tests[0] + epf.VAL_DAYS   # premier jour du test
    te = np.arange(t, tests[-1] + 1)
    s = slice(max(0, t - epf.gap(market) - window), t - epf.gap(market))
    sx, sy = epf.Invariant().fit(X[s]), epf.Invariant().fit(Y[s])
    Ytr = sy.transform(Y[s])
    mdl = [LassoLarsIC(criterion='aic', max_iter=2500).fit(np.hstack([sx.transform(X[s]), D[s]]), Ytr[:, h]) for h in range(24)]

    def mae(Xte):
        Z = np.hstack([sx.transform(Xte), D[te]])
        out = np.column_stack([m.predict(Z) for m in mdl])
        out = sy.inverse(np.clip(out, Ytr.min(0) - 0.5, Ytr.max(0) + 0.5))   # même garde-fou que le LEAR retenu (marge 0,5)
        return np.abs(out - Y[te]).mean()
    names = np.array(column_groups(market, model_data(model)))
    ref, rng, rows = mae(X[te]), np.random.default_rng(0), {}
    for g in dict.fromkeys(names):
        cols = np.where(names == g)[0]
        inc = []
        for _ in range(repeats):
            Xp = X[te].copy()
            Xp[:, cols] = Xp[rng.permutation(len(te))][:, cols]
            inc.append(mae(Xp) - ref)
        rows[g] = np.mean(inc)
    out = pd.Series(rows).to_frame('hausse_MAE_EUR')
    out['part_importance_pct'] = 100 * out.hausse_MAE_EUR.clip(lower=0) / out.hausse_MAE_EUR.clip(lower=0).sum()
    out['n_retenues_pct'] = [100 * np.mean([np.mean(m.coef_[np.where(names == g)[0]] != 0) for m in mdl]) for g in out.index]
    return out.sort_values('part_importance_pct', ascending=False)


def gbm_importance(market, end, model, at=None, horizon=None):
    """SHAP de LightGBM. Par défaut, modèle ajusté juste avant le test et contributions sur tout le test ; avec `at`
    (date), modèle ajusté juste avant cette date (comme le réentraînement hebdomadaire) et contributions sur `horizon` jours."""
    import lightgbm as lgb
    epf.END = end
    df, X, D, Y, tests = epf.prepare_lear(market, model_data(model))
    t = tests[0] + epf.VAL_DAYS
    if at is not None:
        start = pd.Timestamp(end) - pd.Timedelta(days=epf.VAL_DAYS + epf.TEST_DAYS - 1)   # premier jour de validation = tests[0]
        t = tests[0] + (pd.Timestamp(at) - start).days
    stop = tests[-1] + 1 if horizon is None else min(t + horizon, tests[-1] + 1)
    name = model.split('+')[0]
    kw = dict(objective='l1' if name == 'gbm' else 'l2', **epf.GBM_TUNING.get(name, {}))
    window = kw.pop('window', 1456)
    p = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=50, colsample_bytree=0.5)
    p.update(kw)
    b = t - epf.gap(market)   # fin de l'apprentissage, comme dans les modèles (epf.gap)
    a = max(0, b - window)
    sy = epf.Invariant().fit(Y[a:b])
    mdl = lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, random_state=0, deterministic=True, force_row_wise=True,
                            n_jobs=8, verbose=-1, **p)
    mdl.fit(epf._panel(X, D, a, b), sy.transform(Y[a:b]).ravel())
    contrib = mdl.predict(epf._panel(X, D, t, stop), pred_contrib=True)[:, :-1]   # dernière colonne = constante
    names = column_groups(market, model_data(model)) + ['jour de semaine', 'heure'] + [RES if n == BASE[-1] else n for n in BASE]   # « même heure » : groupe d'origine
    tab = pd.DataFrame({'groupe': names, 'shap': np.abs(contrib).mean(0)})
    out = tab.groupby('groupe').shap.sum().to_frame('moyenne_abs_shap')
    out['part_importance_pct'] = 100 * out.moyenne_abs_shap / out.moyenne_abs_shap.sum()
    return out.sort_values('part_importance_pct', ascending=False)


def main(market, end, lear_model, gbm_model):
    os.makedirs(os.path.join(ROOT, 'results', 'interpret'), exist_ok=True)
    for kind, fn, mdl in (('lear', lear_importance, lear_model), ('gbm', gbm_importance, gbm_model)):
        tab = fn(market, end, mdl)
        tab.round(3).to_csv(os.path.join(ROOT, 'results', 'interpret', f'{kind}_{market}_{end}.csv'))
        print(f'=== {market} {end} {mdl}\n{tab.round(2).to_string()}\n', flush=True)


def crisis_gas(at='2022-07-01', horizon=91):
    """Importance SHAP en pleine crise : LightGBM retenu de chaque marché, ajusté juste avant `at` (le gaz cher est alors
    dans son historique), contributions sur les `horizon` jours suivants. Complète l'ajustement d'avant la crise."""
    import json
    for market in ('DE_recent', 'FR_recent'):
        end = '2023-06-30'
        with open(os.path.join(ROOT, 'results', 'protocol', f'choices_{market}_{end}.json'), encoding='utf-8') as fh:
            mdl = json.load(fh)['tree']   # modèle d'arbres retenu (combinaison à trois)
        tab = gbm_importance(market, end, mdl, at, horizon)
        tab.round(3).to_csv(os.path.join(ROOT, 'results', 'interpret', f'gbm_{market}_{end}_{at}.csv'))
        print(f'=== {market} {mdl}, ajusté avant le {at}, {horizon} jours\n{tab.round(2).to_string()}\n', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'crise':   # python src/analysis/interpret.py crise [date]
        crisis_gas(*sys.argv[2:3])
    else:                        # python src/analysis/interpret.py <marché> <fin_test> <modèle_lear> <modèle_gbm>
        main(*sys.argv[1:5])
