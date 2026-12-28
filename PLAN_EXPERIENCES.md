# Plan de correction et d'expériences (2026-12)

Contexte : jusqu'au 2026-11-24, la configuration (`stochastic_degradations`) écrasait le bruit
de tous les trainers. Les modèles « M2 » (`nnUNetTrainerDriftMu0*`) ont donc été entraînés
sur `distal_omission r2 p0.3`, comme M1. Ce sont des **répliques de M1**, pas le modèle
« bruit de bord ». Le vrai M2 s'appelle désormais `nnUNetTrainerDriftMu0Fixed`, avec ses propres
dossiers. L'ancien nom refuse d'entraîner, mais ses checkpoints restent lisibles pour l'inférence.

Règle : chaque calcul répond à une question écrite ici avant le lancement, avec le critère
de décision. `cluster/audit_runs.py` tourne après chaque campagne, avant toute analyse.

## Campagne prioritaire (avant le LT) : vérification, CKA, courbe du bruit de bord

Tout tourne sur le cluster, depuis la racine du dépôt (branche `refactor/structure`).

```bash
# 0. code + environnement (les trainers doivent être copiés dans nnU-Net AVANT le CKA)
git pull && source .env_nnunet && pip install -e . --no-deps
cp nnunet_trainers/nnUNetTrainerDegraded.py \
   "$(python -c "import nnunetv2,os;print(os.path.join(nnunetv2.__path__[0],'training','nnUNetTrainer'))")/"
mkdir -p results/logs

# 1. Les checkpoints sont-ils ceux qui ont produit les scores ? (~10 min, 1 GPU)
python cluster/verify_checkpoints.py --repredict 1 | tee results/logs/verify_checkpoints.log
#    -> results/checkpoint_audit.csv ; tout doit être OK (un WARN « stored epoch » à ±1 est bénin)

# 2. CKA couche par couche, folds 0 et 1 (< 1 h, 1 GPU) ; essai rapide d'abord
python analysis/cka_layers.py --folds 0 --n-per-class 2 --max-cases 2 --out results/cka_trial
nohup python analysis/cka_layers.py --folds 0 1 > results/logs/cka.log 2>&1 &
#    -> results/cka/{cka_f*.csv, class_similarity_f*.csv, cka_layers.png}

# 3. Calibration μ -> changement des labels (CPU, ~1 h), en parallèle
nohup python pipeline/calibrate_drift_mu.py --workers 8 > results/logs/calib_mu.log 2>&1 &
#    -> results/drift_mu_calibration_summary.csv : choisir 3 μ > 0 non saturés
#    retenus : P025 / P100 / P200, volume mesuré +3 / +9 / +19 % (μ = 0 : ≈ +1 %)

# 4. Test mécanique des nouveaux trainers (2 epochs), puis nettoyage OBLIGATOIRE
DOSE_MUS="P025 P100 P200" bash cluster/launch_gpu.sh --tiers MD --folds 0 --debug
#    attendre la fin, vérifier : cat $nnUNet_results/Dataset100_PARSE/*{Fixed,Dose}*/fold_0/noise_manifest.json
#    (pipeline = boundary_drift avec le bon mu ; volume_change croissant avec mu)
rm -rf $nnUNet_results/Dataset100_PARSE/nnUNetTrainer{DriftMu0Fixed,DoseDriftMu*}__nnUNetPlans__3d_fullres \
       results_seeds/M2fix_Drift_mu0 results_seeds/Dose_mu*

# 5. La courbe : vrai M2 (μ = 0) + 3 doses, folds 0 et 1 = 8 runs de 500 epochs
GPUS="0 1" DOSE_MUS="P025 P100 P200" bash cluster/launch_gpu.sh --tiers MD --folds 0 1
bash cluster/launch_gpu.sh --status

# 6. Analyse, dès que des folds sont finis (courbe partielle possible)
python analysis/drift_dose_curve.py --folds 0 1
#    -> results/drift_dose_curve.csv, results/figures/drift_dose_curve.png
```

Ce que chaque étape permet de dire :
- **1** : si tout est OK, les scores du papier viennent bien de ces checkpoints. Un FAIL bloque le CKA pour ce modèle.
- **2** : CKA(M0, M1) comparé au plancher de même convention (M0/M0_s1, M1/M1_s1/M1rep, soit 4 réseaux omission). Là où la paire croisée sort du plancher, la convention est installée. Le tableau « fine ↔ poumon » par couche est la version mesurée de la slide 7.
- **5–6** : hypothèse A (un μ fait mieux que M0 sur R*, au-delà du plancher M0_s1 − M0) ou B (aucun). Mesuré localement sur les folds 0 et 1, le plancher vaut : HD95 −0,09 mm [−0,25 ; 0,00], NSD@2 +0,0004 [−0,0006 ; 0,0013], clDice −0,0009 [−0,0033 ; 0,0015]. Le volume prédit bouge de −0,9 % [−1,5 ; −0,4] avec la seule graine.

Coût de l'étape 5 : 8 runs d'environ 10 h chacun sur un A40 seul, soit 80 h GPU (environ 40 h avec 2 GPU, 20 h avec 4). Pour gagner du temps, lancer `--tiers M` tout de suite et `--tiers D` après la calibration (étape 3).

Limite connue : le drift ne déplace que la bande de surface (±1 voxel). La calibration (étape 3) ne montre pas de saturation jusqu'à μ = 2 (+19 % de volume contre +9 % à μ = 1), d'où P200 plutôt que P050.

## Étapes, par coût croissant

| # | Où | Coût | Commande | Question / résultat attendu |
|---|---|---|---|---|
| C0 | cluster, CPU | minutes | `git pull && pip install -e . --no-deps && python cluster/audit_runs.py` | Inventaire de tous les folds : bruit réellement appliqué, état (final / en cours / vide). Rapatrier `results/run_manifest.csv`. |
| L1 | Mac, CPU | minutes | à écrire : ι(M1, ancien M2) sur `results/metrics.csv`, 5 folds | Le contrôle négatif « même convention » tient-il sur 85 cas (au lieu de 34) ? |
| L2 | Mac, CPU | minutes | à écrire : M1 contre ancien M2, par fold | Plancher de variance « graine » pour l'omission, sur les 5 folds. |
| L3 | Mac, CPU | ~1 h | `pipeline/calibrate_noise.py` / `calibration_85.py`, `boundary_drift` sur une grille de μ, 85 cas | ΔV et NSD de chaque μ. Sert à choisir la grille de la dose (C4) par ΔV visé. |
| L4 | Mac, CPU | ~1 h | à écrire : CKA couche par couche (M0, M1, ancien M2), fold 0, après `pip install nnunetv2` dans un environnement séparé | Où la convention s'installe : CKA(M0, M1) comparé au plancher CKA(M1, ancien M2). |
| C1 | cluster, GPU | ~10 min | `bash cluster/launch_gpu.sh --tiers M --folds 0 --debug` | Le vrai M2 tourne-t-il ? Vérifier `noise_manifest.json` : `boundary_drift` et `volume_change` de l'ordre de +1 %. Puis supprimer le fold de test (voir plus bas). |
| C2 | cluster, GPU | 2 runs (~10 h/run) | `bash cluster/launch_gpu.sh --tiers M --folds 0 1` | **Pilote du vrai M2** (34 cas) : M0 contre M2 sur R* et R⁻. Faut-il partager la convention de la référence pour en profiter ? |
| C3 | cluster, GPU | 3 + 2 runs | `--tiers M --folds 2 3 4`, puis `--tiers S --folds 0 1` | M2 sur 85 cas (correction du papier) et plancher de graine pour M2. M0_s1 et M1_s1 déjà faits : ils sont sautés. |
| C4 | cluster, GPU | 6 à 12 runs | trainers à écrire après L3 et C2 | Dose du bruit de bord (slide 6, hypothèse A ou B) : 3 μ non nuls × folds 0 et 1, μ = 0 étant le vrai M2. Graines supplémentaires seulement là où l'écart à M0 est proche du plancher. |

Points de décision :
- **après C1** : si `noise_manifest.json` n'indique pas `boundary_drift`, ou si le ΔV observé est incohérent avec L3, on s'arrête.
- **après C2** : si l'effet est loin du plancher (L2), C3 sert surtout à la correction du papier ; sinon, C3 est indispensable avant de conclure.
- **C4** ne démarre qu'après C2 et L3.

Les 500 epochs sont gardés, pour que M2 reste comparable à M0 et M1.

## Nettoyage après le test C1

```bash
bash cluster/launch_gpu.sh --stop
rm -rf "$nnUNet_results"/Dataset100_PARSE/nnUNetTrainerDriftMu0Fixed__nnUNetPlans__3d_fullres/fold_0 \
       results_seeds/M2fix_Drift_mu0
```

## Assainissement du code (sans calcul)

- Renommer `M2_Drift_mu0` dans les analyses (`analysis/*.py`, `pipeline/report*.py`) : l'ancien M2 devient « M1 réplique », le nouveau `M2fix_Drift_mu0`. Ses scores sont dans `results_seeds/M2fix_Drift_mu0/metrics.csv`.
- Tableau des affirmations chiffrées de `report/isbi/main_isbi.tex`, avec un statut pour chacune : correcte / fausse (M2) / à remesurer.
- Tests sur jouets pour HD95 et NSD, et pour l'omission.
- Archiver l'étude `boundary_shift` (non commitée) : `prgt/noise.py`, `configs/dose_grid.yaml`, `cluster/{make_dose_config,prepare_dose}.py`, `analysis/dose_training.py`, `pipeline/calibrate_dose.py`, `tests/test_noise_shift.py`.

## Journal

### 2026-12-23 : la courbe de dose n'a pas encore été entraînée
- `audit_runs.py` : M2fix (μ = 0), P025, P100 et P200 n'existent qu'au fold 0, avec **2 epochs** (test `--debug` de l'étape 4). Leurs `metrics.csv` ne sont **pas interprétables** ; ces dossiers doivent être supprimés avant l'étape 5.
- Le test mécanique est réussi : `boundary_drift`, bon μ partout, changement de volume des labels +0,95 % / +3,3 % / +9,5 % / +18,9 % (attendu : ≈ +1 / +3 / +9 / +19 %).
- μ = 0 n'est pas « sans bruit » : c'est un bruit de bord sans biais imposé (r = 1, p = 0,5). La référence sans bruit est M0.

**Prédiction de Matis, écrite avant tout score valide** : hypothèse B. La dégradation est continue avec la dose, dès μ = 0 ; il n'y a pas d'effet bénéfique de type augmentation de données. Pas de prédiction chiffrée.

### 2026-12-26 : fold 0 entraîné, campagne automatisée
- Fold 0 fini pour les 4 modèles : 500 epochs, bon bruit, bon μ (audit). Le GPU est ensuite resté inoccupé : les 4 orchestrateurs recalculaient chacun les mêmes scores.
- `cluster/campaign.py start | status | stop` remplace les étapes 5 et 6 et le lancement du vrai M2 : fold 1 des 4 modèles, puis folds 2, 3, 4 du vrai M2 (85 cas), scores en parallèle, contrôle de chaque fold, courbe de dose (folds 0 et 1).
- Priorité décidée : corriger le faux M2 sur les 85 cas avant le gel des résultats (5 janvier).

### 2026-12-28 : critère de décision pour le vrai M2, écrit avant d'ouvrir ses scores
**Question** : quand la référence passe de R* à R⁻ (omission), le vrai M2, qui n'a jamais vu d'omission, passe-t-il devant M0 comme le fait M1 ?

**Prédiction de Matis** : aucune (« je ne sais pas du tout »). Le résultat sera donc présenté comme exploratoire, pas comme la confirmation d'une hypothèse.

**Mesures** : HD95 et NSD@2, les deux métriques où M1 s'inverse dans l'article. 85 cas, et la règle de l'article : interaction ι significative (Wilcoxon apparié, correction BH sur les 126 tests, le vrai M2 remplaçant l'ancien), changement de signe de la différence moyenne, et |Δ sous R⁻| ≥ MDD.

| Verdict (par métrique) | Condition | Conséquence pour l'article |
|---|---|---|
| **A**, il s'inverse | M2/M0 remplit la règle | L'affirmation « un modèle sans omission s'inverse aussi » est rétablie, avec de nouveaux chiffres. |
| **B**, il ne s'inverse pas | La règle n'est pas remplie **et** ι(M1, M0) dépasse ι(M2, M0), test apparié significatif | L'affirmation est retirée : profiter de R⁻ demande d'avoir appris sa convention. |
| **Non résolu** | Ni A ni B | L'affirmation est retirée, sans conclure à B. |

Le fold 0 seul (17 cas) est descriptif : il ne donne aucun verdict et ne change pas ce critère.
