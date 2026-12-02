# Day-Ahead Electricity Price Forecasting in Germany and France

---

# 1. Project Information

- **Project Title:** Day-Ahead Electricity Price Forecasting. Which Data and Models Improve the Forecast?
- **Group Members:**
  - Stella GROSJEAN
  - Juline LAZZARO
  - Giulia LUPI
  - Victor LIVERA
- **Course Name:** AI In Finance
- **Instructor:** Nicolas De Roux & Mohamed EL FAKIR
- **Submission Date:** 09/12/2026

---

# 2. Project Description

Chaque jour avant midi, l'électricité du lendemain est achetée et vendue heure par heure lors de l'enchère day-ahead européenne.
Ce prix sert de référence à tout le système électrique. Les producteurs, les fournisseurs, les gestionnaires de batteries et les industriels s'appuient sur lui pour décider quand produire, stocker ou consommer.
Le prévoir est difficile, car il dépend du vent, du soleil, de la consommation, du prix du gaz et de la situation des pays voisins.
Le prix connaît aussi des pics, qui ont atteint près de 3 000 €/MWh en 2022, et l'essor du solaire multiplie les heures à prix négatif.
Le projet part d'un article de référence écrit par Jędrzejewski, Lago, Marcjasz et Weron en 2022, ainsi que du benchmark publié par Lago et al. en 2021.
Il cherche à savoir **jusqu'où on peut aller** dans cette prévision en ajoutant des données et en essayant d'autres modèles.

---

# 3. Project Goal

Le projet vise à prévoir, chaque jour avant l'enchère, les **24 prix horaires du lendemain** en Allemagne (zone DE-LU) et en France. Il cherche à répondre à deux questions.

1. Quelles données supplémentaires améliorent la prévision ?
2. Les modèles non linéaires, comme le gradient boosting, la forêt aléatoire et le réseau de neurones, font-ils mieux qu'un modèle linéaire bien construit ?

Une solution réussie bat nettement les références naïves et le modèle de référence de la littérature, appelé LEAR, et ce gain doit être statistiquement significatif.
Elle doit être évaluée sur des périodes de test qui n'ont jamais servi à faire les choix, sans fuite d'information, et elle doit apporter une valeur économique mesurable.

---

# 4. Task Definition

- **Task Type:** Il s'agit d'une régression sur série temporelle avec plusieurs sorties, puisque le modèle prévoit les 24 heures du lendemain.
- **Input Variables:** Les variables de base sont les prix passés de J-1, J-2, J-3 et J-7, les prévisions de consommation et d'éolien plus solaire pour J, J-1 et J-7, et le jour de la semaine.
  Nous y ajoutons des groupes de données, par exemple les prix des voisins, le gaz, le CO2, le charbon, le Brent, l'intraday, les flux, les disponibilités, le nucléaire, les réservoirs, le calendrier, les prévisions des voisins et l'éolien seul.
  Nous testons aussi les prix suisse et britannique du jour J, les indisponibilités annoncées, le domaine flow-based et les erreurs des prévisions. La section 5 décrit toutes ces variables.
- **Target Variable:** La cible est le prix day-ahead horaire, en €/MWh, de chacune des 24 heures du jour J.
- **Evaluation Metric(s):** Le critère principal est la MAE. Nous calculons aussi la RMSE, le R² et un test de Diebold-Mariano multivarié avec correction de Holm pour juger de la significativité.
  Nous mesurons enfin la valeur économique par le gain d'une batterie pilotée par la prévision, exprimé en pourcentage du gain obtenu avec une prévision parfaite.

---

# 5. Dataset Description

## Dataset Overview

- **Number of samples:** Chaque marché compte 70 848 heures, du 01/10/2018 au 30/10/2026, soit 2 952 jours. Chaque jour prévu est un échantillon qui contient 24 cibles.
- **Number of features:** Le modèle de base utilise 247 variables, soit 10 blocs de 24 heures et 7 indicateurs de jour de semaine. Avec les données retenues, il en utilise 882 en Allemagne et 921 en France.
- **Target variable:** La cible est le prix day-ahead horaire, en €/MWh.
- **Data source:**
  - Le site [energy-charts.info](https://www.energy-charts.info) du Fraunhofer ISE fournit les prix de l'électricité, du gaz THE et du CO2 EUA, ainsi que les prévisions, les flux, la production, les disponibilités et les réservoirs. Il reprend les données d'ENTSO-E et de SMARD sous licence CC BY 4.0.
  - Yahoo Finance fournit le gaz TTF, l'ETF carbone KRBN, le charbon API2 et le Brent.
  - ENTSO-E Transparency fournit les indisponibilités et les prévisions des voisins. JAO fournit le domaine flow-based Core. LCCC fournit le prix britannique et regelleistung.net fournit les prix des réserves.
  - EEX fournit les enchères de CO2, RTE fournit les jours Tempo, GIE AGSI+ fournit les stocks de gaz et OpenHolidays fournit les vacances scolaires.
  - La bibliothèque [epftoolbox](https://github.com/jeslago/epftoolbox) de Lago et al. fournit les jeux de données et les prévisions publiées des modèles LEAR et DNN, qui servent à reproduire l'article dans les parties 1 et 2.

## Feature Description

Le tableau indique pour chaque groupe le dernier jour dont la donnée est connue avant l'enchère, qui a lieu en J-1 à 12h.

| Variable (groupe) | Description | Type | Décalage |
|---|---|---|---|
| Prix passés | Prix day-ahead horaires de J-1, J-2, J-3 et J-7 | Numérique, 24 h chacun | J-1 au plus tard |
| Exog1 | Prévision day-ahead de consommation pour J, J-1 et J-7 | Numérique, 24 h | J, car elle est publiée avant l'enchère |
| Exog2 | Prévision day-ahead d'éolien plus solaire pour J, J-1 et J-7 | Numérique, 24 h | J |
| Jour de semaine | Du lundi au dimanche | Catégoriel, en one-hot | Connu à l'avance |
| `neighbors` | Prix day-ahead des zones voisines | Numérique, 24 h par voisin | J-1 |
| `ttf`, `the`, `krbn`, `eua`, `coal`, `brent` | Gaz, CO2, charbon et pétrole | Numérique, journalier | Clôture de J-2 |
| `fc_neighbors` | Prévisions de consommation, d'éolien et de solaire de trois voisins | Numérique, 24 h chacune | J |
| `split_res` | Prévision d'éolien seul | Numérique, 24 h | J |
| `calendar` | Jours fériés de J, J-1 et J-7, fériés régionaux, ponts et Noël | Binaire | Connu à l'avance |
| `intraday`, `flows`, `avail`, `nuke`, `hydro` | Intraday, flux, disponibilités, nucléaire réalisé et réservoirs | Numérique | J-2, et J-14 pour les réservoirs |
| `ch_price`, `gb_price` | Prix day-ahead suisse et britannique de J | Numérique, 24 h | J, car ces enchères ont lieu avant 12h en J-1 |
| `outages`, `outages_nb`, `outages_tx` | Indisponibilités annoncées des centrales, des centrales voisines et des lignes | Numérique | J, telles que connues en J-1 à 10h UTC |
| `fc_neighbors2`, `flowbased` | Prévisions d'autres voisins et domaine flow-based de JAO | Numérique | J |
| `tso_err`, `agsi`, `reserves`, `eua_auction`, `tempo`, `school` | Erreurs des prévisions, stocks de gaz, prix des réserves, enchère de CO2, jours Tempo et vacances | Numérique ou binaire | Entre J-3 et J selon la source |

Le script `python src/data_collection/check_timing.py` vérifie automatiquement qu'aucune donnée publiée après l'enchère n'est utilisée.

## Target Variable

La variable `Price` est le prix day-ahead horaire de la zone, en €/MWh, pour chacune des 24 heures du lendemain. Elle peut être négative quand la production renouvelable est excédentaire.

## Data Types

Le jeu de données contient des séries temporelles horaires, comme les prix, les prévisions et les flux, et des séries journalières, comme les combustibles, le CO2 et les réservoirs.
Il contient aussi des variables calendaires binaires et le jour de la semaine, qui est une variable catégorielle.

## Data Distribution

Les prix sont très asymétriques et ont des queues épaisses. Ils montent jusqu'à 2 988 €/MWh en France en 2022. Ils descendent jusqu'à −500 €/MWh en Allemagne en 2023, puis jusqu'à −499 €/MWh en Allemagne et −497 €/MWh en France en 2026.
La part des heures à prix négatif passe de 0,3 à 3,4 % en 2019-2020 à 6,5 % en Allemagne et 7,8 % en France en 2026.
On distingue deux régimes, à savoir la crise de l'énergie de 2021 à 2023 et la période récente.
Les figures `figures/eda_*.png` et le notebook `notebooks/exploration.ipynb` illustrent ces distributions.

## Data Quality

- Les séries horaires utilisées ne contiennent aucune valeur manquante. Le fichier `data/FR_recent.csv` ne contenait pas 11 jours, car le téléchargement écarte les jours où une des séries est incomplète. Dix de ces jours tombent dans la période utilisée, qui commence le 01/10/2018.
  Nous avons remis ces jours dans le calendrier, car les retards J-k sont comptés en lignes et un jour absent décalerait toutes les variables.
  Les prévisions manquantes sont remplacées par celles de la même heure la veille.
  Nous avons aussi interpolé 11 heures isolées de la prévision française d'éolien plus solaire. Les données allemandes n'en ont eu besoin pour aucune heure.
- Les changements d'heure sont gérés en travaillant en heure UTC.
- Certaines séries en remplacent d'autres, faute de mieux. Pour l'Allemagne, energy-charts publie la puissance disponible des centrales au lignite, à la houille et au gaz, et c'est le groupe `avail`.
  La série équivalente pour le nucléaire français est vide chez energy-charts sur toutes les années. Le groupe `nuke` utilise donc à la place la production nucléaire française réellement observée, en moyenne journalière de J-2.
  Ce n'est qu'une approximation, car une centrale peut être disponible sans produire. Le groupe `outages` complète cette information avec les indisponibilités annoncées sur ENTSO-E.
  L'ETF KRBN sert de proxy du prix du carbone. Cette série n'existe que depuis le 31/07/2020 et vaut zéro avant cette date. Le modèle final français la remplace par le prix du CO2 EUA.
  La série du charbon API2 n'est plus publiée sur Yahoo Finance depuis le 26/12/2025. Après cette date, nous avons répété sa dernière valeur connue, sans rien inventer et sans utiliser d'information future.
  Ce choix n'a aucun effet sur les résultats, car le charbon a été testé sur la validation de 2023-2024, quand la série existait encore, et il n'a été retenu dans aucun des deux modèles finaux.
- Deux sources de prévisions françaises présentent de petits écarts sur 0,7 % des heures. Nous les avons gardés tels quels.

---

# 6. Data Preprocessing

- **Valeurs manquantes.** Nous avons reconstruit les jours manquants, car les retards J-k sont comptés en lignes et un trou décalerait toutes les variables.
  Les séries journalières sont prolongées par la dernière valeur connue, et jamais par une valeur future.
- **Décalages contre les fuites d'information.** Chaque variable est décalée pour n'utiliser que ce qui est connu avant l'enchère de J-1 à 12h, comme le décrit la section 5.
- **Transformation de la cible et des variables.** Pour le LEAR et le DNN, nous appliquons une normalisation par la médiane et la MAD, suivie d'une transformation arcsinh. Elle est recalculée sur chaque fenêtre d'apprentissage.
  Cette transformation limite le poids des pics et des prix négatifs, qu'une simple standardisation laisserait dominer.
- **Encodage.** Le jour de la semaine est encodé en one-hot pour le LEAR et le DNN, et en entier pour les arbres.
  Pour LightGBM, chaque ligne correspond à un jour et à une heure, et l'heure est ajoutée comme variable.
- **Découpage temporel.** Nous n'utilisons pas de découpage aléatoire, car il ferait voir le futur au modèle.
  La validation couvre 364 jours, puis le test couvre les 728 jours suivants, dans l'ordre du temps, comme le décrit la section 7.

---

# 7. Modeling Approach

## Chosen Models

- **Références naïves.** Ce sont neuf références simples, toutes rapportées. Huit sont des règles sans apprentissage, comme « demain sera comme aujourd'hui », et la neuvième est une régression autorégressive horaire. Elles fixent le niveau à battre.
- **LEAR.** Ce modèle estime une régression par heure, soit 24 régressions, et sélectionne automatiquement les variables utiles grâce au LASSO. Il peut extrapoler au-delà des prix déjà vus.
  Il est recalé chaque jour sur quatre fenêtres de 8 semaines, 12 semaines, 3 ans et 4 ans, et sa prévision est la moyenne des quatre.
- **LightGBM.** Ce modèle de gradient boosting assemble des centaines de petits arbres de décision, chacun corrigeant les erreurs des précédents.
  Il capte les effets non linéaires, mais ne prévoit pas au-delà des prix déjà vus. Nous l'avons testé avec une perte L1 et une perte L2, ainsi qu'avec quatre variantes de réglage.
- **Forêt aléatoire.** Ce modèle de bagging fait la moyenne de nombreux arbres indépendants. Il sert de point de comparaison avec le boosting.
- **DNN.** Ce petit réseau de neurones (MLP) à deux couches prévoit les 24 heures d'un coup. Nous faisons la moyenne de quatre initialisations.
- **Combinaisons.** Une combinaison fait la moyenne de deux modèles (la paire) ou de trois modèles (le trio). Le modèle qui s'est le moins trompé récemment y reçoit le poids le plus fort. Les erreurs des modèles se compensent en partie.

## Modeling Strategy

- **Pourquoi ces modèles.** Le LEAR et le DNN sont les deux modèles de référence de Lago et al. (2021).
  Le LEAR convient à nos données, car il trie lui-même environ 900 variables très corrélées et il peut extrapoler quand des niveaux de prix jamais vus apparaissent, comme pendant la crise de 2022.
  LightGBM, la forêt aléatoire et le DNN captent les effets non linéaires, comme la forte hausse du prix quand les centrales à gaz deviennent nécessaires.
  Nous avons écarté SARIMA dès le départ, car il est univarié. Nous n'avons pas testé de LSTM ni de Transformer, ce qui constitue une limite du projet.
- **Nous commençons par les modèles simples.** Les références naïves passent en premier, puis le LEAR de base. Nous ajoutons ensuite les données une par une, puis nous essayons les modèles non linéaires et les combinaisons.
- **Une seule procédure de sélection est appliquée de la même façon à chaque pays.** Elle comporte cinq étapes.
  1. Chacune des 22 sources est ajoutée seule au modèle LEAR + tout, sur la période de validation. Le remplacement de TTF et KRBN par THE et EUA constitue un essai supplémentaire, soumis à la même règle.
  2. Une source est retenue si elle fait baisser la MAE d'au moins 0,5 %, ou si elle la fait baisser avec un test de Diebold-Mariano dont la p-valeur est inférieure à 0,10.
  3. Le LEAR final est le meilleur en validation parmi plusieurs candidats. Ces candidats sont le LEAR de base, le LEAR + tout, chaque source retenue prise seule, le remplacement de TTF et KRBN par THE et EUA, et la réunion de tout ce qui a été retenu.
  4. LightGBM, ses variantes, la forêt aléatoire et le DNN reçoivent les mêmes données retenues.
  5. Le modèle final est le meilleur en validation parmi le LEAR final, la paire et le trio.
- **Réglage des hyperparamètres.** La pénalité du LASSO est choisie par le critère AIC.
  La marge du garde-fou, les réglages de LightGBM et les fenêtres des combinaisons sont choisis sur la validation.
- **Pas de validation croisée aléatoire.** Elle ne respecte pas l'ordre du temps et ferait voir le futur au modèle.
  La validation va du 03/11/2023 au 31/10/2024 et sert à faire tous les choix. Le test va du 01/11/2024 au 29/10/2026 et mesure le résultat sans revenir sur ces choix.
  Pendant ces deux périodes, chaque modèle est réentraîné sur le passé du jour prévu, chaque jour pour le LEAR et chaque semaine pour LightGBM et le DNN. Seuls les choix restent figés pendant le test.
- **Le modèle final est le trio LEAR + DNN + LightGBM dans les deux pays.** Ses poids sont recalculés sur les sept derniers jours connus.
  Les sources retenues pour chaque pays figurent dans les fichiers `results/protocol/choices_<marché>_<fin>.json`.
- **Un test de robustesse vérifie que la méthode résiste à une crise imprévue.** Nous avons refait toute la procédure avec une validation du 04/07/2020 au 02/07/2021 et un test du 03/07/2021 au 30/06/2023.

## Evaluation Metrics

- **La MAE** mesure l'erreur moyenne en €/MWh. Elle est facile à lire et résiste bien aux pics, ce qui en fait notre critère de choix.
- **La RMSE** pénalise davantage les grosses erreurs, qui coûtent cher à un opérateur.
- **Le R²** mesure la part de la variance expliquée par le modèle.
- **Le test de Diebold-Mariano multivarié** indique si un gain est significatif. Nous lui appliquons la correction de Holm, car nous faisons de nombreuses comparaisons.
- **La valeur économique** est mesurée par une batterie de 1 MW et 4 MWh pilotée par la prévision. Elle fait au plus un ou deux cycles par jour, elle est payée aux prix réels, et son gain est exprimé en pourcentage du gain obtenu avec une prévision parfaite.
  Comme le rappelle le cours 2, « la précision n'est pas la valeur économique ».

Le tableau suivant donne la MAE sur le test de deux ans, du 01/11/2024 au 29/10/2026.

| Modèle | MAE Allemagne | MAE France |
|---|---|---|
| Meilleure référence naïve (régression AR horaire) | 26,62 | 22,05 |
| LEAR de base | 15,02 | 16,65 |
| **Modèle final (LEAR + DNN + LightGBM)** | **11,87** | **14,17** |

Par rapport au LEAR de base, le modèle final réduit l'erreur de 21 % en Allemagne et de 15 % en France, et ce gain est significatif après la correction de Holm.
Une batterie pilotée par le modèle final gagne 98 % en Allemagne et 95 % en France de ce qu'elle gagnerait avec une prévision parfaite, à raison d'un cycle par jour.
Sur le test de robustesse, la MAE vaut 19,09 en Allemagne et 19,04 en France, contre 25,25 et 24,78 pour le LEAR de base.
Le notebook `selected_approach/approche_retenue.ipynb` détaille ces résultats, et le dossier `results/protocol/` contient tous les chiffres.

---

# 8. Project Structure

```
├── README.md                  ce fichier
├── PROJECT_GUIDELINES.md      consignes du cours
├── requirements.txt           dépendances avec les versions exactes utilisées
├── data/                      données utilisées au format CSV (les données brutes de data/raw, environ 6,6 Go, ne sont pas versionnées)
│   ├── DE.csv, FR.csv, BE.csv, NP.csv, PJM.csv   jeux de données de l'article pour les parties 1 et 2
│   ├── DE_recent.csv, FR_recent.csv, ...         jeux de données 2018-2026 construits pour le projet
│   ├── ec/                    séries energy-charts utilisées par les modèles
│   ├── entsoe/                indisponibilités et prévisions des voisins issues d'ENTSO-E
│   ├── jao/                   domaine flow-based Core issu de JAO
│   └── other/                 stocks de gaz, enchères de CO2, prix britannique, réserves, jours Tempo et vacances
├── notebooks/exploration.ipynb                 exploration des données
├── selected_approach/approche_retenue.ipynb    approche retenue avec le protocole, les résultats, la robustesse et l'interprétation
├── src/
│   ├── data_collection/       téléchargement, construction et contrôle des données
│   │   ├── download_*.py, build_all.py, build_entsoe.py   téléchargement et construction des données
│   │   └── check_timing.py    vérifie qu'aucune donnée publiée après l'enchère n'est utilisée
│   ├── modeling/              modèles, prévisions et évaluation
│   │   ├── epf.py             variables, modèles (LEAR, MLP, LightGBM, forêt) et calcul des prévisions
│   │   ├── protocol.py        validation, test, naïfs, combinaisons, métriques et évaluation finale
│   │   ├── evaluate.py, evaluate_recent.py   reproduction de l'article pour les parties 1 et 2
│   │   └── modal_run.py       même calcul sur des machines distantes avec Modal, de façon optionnelle
│   └── analysis/              exploration, interprétation, figures et présentation
│       ├── eda.py             figures et tableaux d'exploration
│       ├── interpret.py       importance par groupe, par permutation pour le LEAR et par SHAP pour LightGBM
│       ├── diagnostics.py     correction de Holm et biais de sélection
│       ├── figures.py, figures_slides.py   figures des résultats et de la présentation
│       └── build_presentation.js   génération de la présentation
└── docs/Presentation_prevision_prix_electricite.pptx   présentation finale
```

**Nous avons ajouté trois dossiers par rapport au modèle du cours.** Ils doivent rester à la racine, car les scripts calculent leurs chemins à partir de la racine du projet.

- Le dossier `figures/` contient les figures d'exploration (`eda_*.png`) et de résultats (`res_*.png`). Le sous-dossier `figures/slides/` contient celles de la présentation.
- Le dossier `results/protocol/` contient les résultats de l'approche retenue. On y trouve les choix figés (`choices_<marché>_<fin>.json`), les comparaisons de validation (`val_*.csv`) et les résultats du test (`test_*.csv`).
  Le dossier `results/interpret/` contient les importances des variables, et les fichiers `results/eda_*.csv` contiennent les tableaux d'exploration.
  Les fichiers `results/metrics*.csv`, `results/naives.csv` et `results/dm_tests*.csv` contiennent les résultats de la reproduction de l'article, dans les parties 1 et 2.
  Les fichiers de prévisions, qui pèsent environ 800 Mo, ne sont pas versionnés. Ils se recalculent avec `src/modeling/epf.py`.
- Le dossier `forecasts_paper/` contient les prévisions publiées avec l'article de référence, qui servent à le reproduire dans les parties 1 et 2.

---

# 9. Installation

```bash
pip install -r requirements.txt
```

Nous avons utilisé Python 3.14, et les versions exactes des bibliothèques figurent dans `requirements.txt`.

**Pour relire les résultats rapidement**, il suffit d'ouvrir les deux notebooks, qui lisent les dossiers `data/`, `results/` et `figures/`.

```bash
python src/modeling/epf.py protocol DE_recent 2026-10-29 val lear,lear+all
python src/modeling/protocol.py select DE_recent 2026-10-29
python src/modeling/protocol.py test DE_recent 2026-10-29 DE_recent 2023-06-30 FR_recent 2026-10-29 FR_recent 2023-06-30
python src/modeling/protocol.py battery
python src/data_collection/check_timing.py
python src/analysis/diagnostics.py
python src/analysis/eda.py
python src/analysis/figures.py val
python src/analysis/figures.py test
python src/analysis/figures.py interpret
```

Le script `python src/analysis/interpret.py <marché> <fin> <modèle_lear> <modèle_gbm>` calcule les importances des variables avant la dernière commande.

La commande `python src/modeling/protocol.py todo <marché> <fin> <val2|test>` indique les modèles qui restent à calculer pour une période.
Les données utilisées par les modèles sont déjà dans le dossier `data/`, donc il n'est pas nécessaire de les télécharger.
Seules les données brutes (environ 6,6 Go) ne sont pas dans le dépôt. Pour tout reconstruire depuis zéro, il faut les retélécharger avec `src/data_collection/download_all.py`, puis reconstruire les fichiers de `data/` avec `src/data_collection/build_all.py`.
Les scripts ENTSO-E et AGSI demandent une clé personnelle. Il faut placer la clé ENTSO-E dans `transparency_key.txt` à la racine, ou dans la variable `ENTSOE_KEY`, et la clé AGSI dans `agsi_key.txt` à la racine.
Le `.gitignore` exclut ces fichiers du dépôt.
