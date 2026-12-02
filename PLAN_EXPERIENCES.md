# Plan de correction et d'expériences (2026-12)

Contexte : jusqu'au 2026-11-24, la configuration (`stochastic_degradations`) écrasait le bruit
de tous les trainers. Les modèles « M2 » (`nnUNetTrainerDriftMu0*`) ont donc été entraînés
sur `distal_omission r2 p0.3`, comme M1. Ce sont des **répliques de M1**, pas le modèle
« bruit de bord ». Le vrai M2 s'appelle désormais `nnUNetTrainerDriftMu0Fixed`, avec ses propres
dossiers. L'ancien nom refuse d'entraîner, mais ses checkpoints restent lisibles pour l'inférence.

Règle : chaque calcul répond à une question écrite ici avant le lancement, avec le critère
de décision. `cluster/audit_runs.py` tourne après chaque campagne, avant toute analyse.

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
