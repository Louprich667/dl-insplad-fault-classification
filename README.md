# ⚡ Classification de défauts sur lignes haute tension — Deep Learning (InsPLAD)

Étude expérimentale de Deep Learning sur le dataset **InsPLAD** (partie *supervised fault classification*) : classification d'imagettes de composants de lignes électriques issues d'inspections par drone en 4 classes (`good`, `rust`, `missing-cap`, `bird-nest`).

Projet réalisé dans le cadre du cours de Deep Learning (M2 Électronique & Télécommunications, **HE2B ISIB**, Bruxelles — enseignant Gwendal Le Vaillant).

**Auteur :** Youssef Lourich

<p align="center">
  <img src="results/fig2_architectures.png" width="49%" alt="Comparaison des architectures en validation">
  <img src="results/fig4_data_size.png" width="49%" alt="Impact de la taille du jeu d'entraînement : CNN vs ResNet-18">
</p>

---

## Contenu du dépôt

| Dossier / fichier | Contenu |
|---|---|
| `src/config.py` | Chemins (détection automatique local / Google Colab) et `SEED = 42` |
| `src/split.py` | Nettoyage (exclusion des copies pré-augmentées ×10) + split 70/15/15 stratifié et groupé par photo DJI (`StratifiedGroupKFold`) |
| `src/data.py` | `Dataset` PyTorch, transforms (normalisation ImageNet, augmentations sur `train` uniquement), `DataLoader`, sur-échantillonnage et bruit contrôlé |
| `src/models.py` | `SimpleMLP` (19,3 M params), `SimpleCNN` maison (94 k params) et `ResNet-18` pré-entraîné ImageNet (gelé ou fine-tuné) |
| `src/train.py` | Boucle d'entraînement PyTorch pure, suivi train/val, early stopping, sauvegarde du meilleur modèle |
| `src/evaluate.py` | Métriques (`accuracy`, `balanced_accuracy`, `macro-F1`, F1 par classe), matrices de confusion et grille d'erreurs |
| `src/utils.py` | Reproductibilité (`set_seed`), sélection GPU/CPU, export JSON |
| `configs/` | 26 fichiers YAML (un par expérience, tous les hyperparamètres versionnés) |
| `scripts/` | Lancement par groupe d'expériences, pré-redimensionnement 224×224, sanity check, évaluation test, génération du rapport HTML |
| `notebooks/00_colab_setup.ipynb` | Montage Google Drive en volume + décompression rapide sur `/content/` (secours Colab) |
| `notebooks/01_exploration.ipynb` | EDA : histogrammes des classes, pré-augmentation ×10, grille d'exemples, tailles d'images, biais de campagne 2020/2021 |
| `notebooks/02_split.ipynb` | Vérification des effectifs par split et zéro fuite de photos DJI entre `train`, `val` et `test` |
| `notebooks/05_analyse.ipynb` | Agrégation des 26 expériences et génération des figures finales |
| `results/` | Figures finales, matrices de confusion, tableaux CSV et `rapport_avancement_InsPLAD.html` |

*(Les données brutes `data/`, les checkpoints `outputs/` et l'environnement `.venv/` sont exclus de Git via `.gitignore`.)*

---

## Démarche scientifique

```
InsPLAD zip (11 525 images)
   │
   ├─► Exclusion des 2 403 copies pré-augmentées (_0.._8) + harmonisation labels (corrosão→rust, normal→good)
   │
   ▼
9 122 images originales (95,5 % good / 4,5 % défauts)
   │
   ├─► Split 70 / 15 / 15 stratifié par (composant, classe) et groupé par photo DJI (0 fuite)
   │
   ▼
Sanity check (glass-insulator) ──► 25 expériences (architectures, régularisation, taille, qualité, déséquilibre)
   │                                (tous les choix faits sur val uniquement)
   ▼
Évaluation finale UNIQUE sur le jeu de TEST (1 368 images jamais vues)
```

| Étape / choix | Détail |
|---|---|
| **Nettoyage des données** | Le `train` d'origine contenait des copies augmentées ×10 (`_0.._8`), des dossiers en portugais (`normal`, `corrosão`) et des fuites de photos DJI entre `train` et `val`. Tout a été reconstruit proprement sur les **9 122 images originales** |
| **Zéro fuite de données** | `StratifiedGroupKFold(n_splits=20)` groupé par `DD-MM-YYYY_DJI_XXXX` : **0 photo de drone commune** entre `train` (6 386), `val` (1 368) et `test` (1 368) |
| **Métriques adaptées** | Avec 95,5 % de `good`, l'accuracy seule est trompeuse (baseline triviale = 95,4 % d'accuracy mais 0 % de rappel sur les défauts). Toutes les comparaisons utilisent **Macro-F1**, **Balanced Accuracy** et **matrice de confusion** |
| **Sanity check** | Petit CNN sur `glass-insulator` (binaire, 100 % campagne 2020) : loss initiale `0,690` ($\approx \ln 2$), overfit d'un batch à `100 %`, puis `val macro-F1 = 0,824` |

---

## Résultats clés

### Évaluation finale sur le jeu de TEST (1 368 images jamais vues)

| Modèle | Params entraînés | Accuracy | Balanced Acc | Macro-F1 | F1 `good` | F1 `rust` | F1 `missing-cap` | F1 `bird-nest` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline triviale (`good`) | 0 | 0,9539 | 0,2500 | 0,2441 | 0,976 | 0,000 | 0,000 | 0,000 |
| `SimpleMLP` (image aplatie) | 19,3 M | 0,9569 | 0,3790 | 0,4364 | 0,979 | 0,433 | 0,333 | 0,000 |
| `SimpleCNN` (maison) | 94 k | 0,9656 | 0,4636 | 0,5156 | 0,983 | 0,464 | 0,615 | 0,000 |
| `ResNet-18` gelé (feature extraction) | 2 052 | 0,9810 | 0,7293 | 0,7683 | 0,990 | 0,889 | 0,480 | 0,714 |
| `ResNet-18` fine-tuné | 11,2 M | 0,9868 | 0,7205 | 0,7945 | 0,993 | 0,961 | 0,455 | 0,769 |
| `ResNet-18` + augmentation | 11,2 M | 0,9839 | 0,7026 | 0,7462 | 0,993 | 0,886 | 0,560 | 0,545 |
| **`ResNet-18` + loss pondérée** | **11,2 M** | **0,9861** | **0,8915** | **0,8589** | **0,993** | **0,987** | **0,514** | **0,941** |

<p align="center">
  <img src="results/fig7_final_test_comparison.png" width="54%" alt="Résultats finaux sur le jeu de test">
  <img src="results/cm_25_imb_resnet_weighted_test.png" width="44%" alt="Matrice de confusion du meilleur modèle sur le jeu de test">
</p>

### Principaux enseignements des 26 expériences

1. **Architectures** : le `MLP` (19,3 M params) mémorise le `train` (`train F1 = 0,952`) mais généralise mal (`test F1 = 0,436`). Le `SimpleCNN` fait mieux avec **200× moins de paramètres** (94 k). Le **Transfer Learning** (ResNet-18) apporte le plus gros saut de performance.
2. **Régularisation** : sur ResNet-18 fine-tuné, l'augmentation de données (`val F1 = 0,900`) et le dropout (`0,896`) réduisent l'écart train/val ; un weight decay trop fort (`0,01`) déstabilise l'apprentissage.
3. **Taille des données** : avec seulement **10 % du train (638 images)**, ResNet-18 pré-entraîné atteint déjà `val F1 = 0,751`, dépassant largement le CNN maison entraîné sur **100 %** des données (`0,512`).
4. **Qualité des données** : bruit gaussien et flou sur `train` font chuter la validation propre de `0,886` à `0,55` (*domain shift*) ; 64 px perd les petits défauts (`0,706`) tandis que 128 px (`0,888`) égale 224 px ; les labels bruités (10 % / 30 %) montrent une mémorisation tardive contre laquelle l'**early stopping** protège.
5. **Déséquilibre des classes** : la **Cross-Entropy pondérée** ($w_c = \frac{N}{K \cdot N_c}$) donne le meilleur modèle en test (**Macro-F1 = 0,859**, **Balanced Accuracy = 0,892**, F1 `bird-nest` = **0,941**).

---

## Limites identifiées

- **Faible effectif de défauts en test** (ex. 8 `bird-nest`, 15 `missing-cap`) → variance élevée entre `val` et `test` (à consolider avec plusieurs seeds).
- **Biais de campagne 2020 / 2021** : sur 3 composants, les `good` proviennent de vols 2020 et les `rust` majoritairement de vols 2021 (risque de raccourci météo/luminosité).
- **Généralisation géographique** : dataset issu d'une seule compagnie électrique brésilienne.

---

## Installer et reproduire

### Matériel utilisé
PC portable Windows avec **NVIDIA GeForce RTX 5060 Laptop (8 Go VRAM, Blackwell)**, Python 3.12, PyTorch `2.11.0+cu128`.

### Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Télécharger `supervised_fault_classification.zip` depuis [InsPLAD (Mendeley Data / GitHub)](https://github.com/andreluizbvs/InsPLAD) et l'extraire dans `data/raw/` (de sorte que `data/raw/defect_supervised/` existe).

### Lancer toute l'étude
```powershell
python -m src.split
python -m scripts.prepare_resized
python -m scripts.sanity_check
python -m src.train --config configs/01_sanity_glass_cnn.yaml
python -m scripts.generate_configs
python -m scripts.run_trivial_baseline
python -m scripts.run_group --group architectures
python -m scripts.run_group --group regularization
python -m scripts.run_group --group data_size
python -m scripts.run_group --group data_quality
python -m scripts.run_group --group imbalance
python -m scripts.eval_final_test
python -m scripts.build_report
```

## Crédits

- Dataset : *InsPLAD: A Dataset and Benchmark for Power Line Asset Inspection in UAV Images*, International Journal of Remote Sensing, 2023 (arXiv:2311.01619) — [github.com/andreluizbvs/InsPLAD](https://github.com/andreluizbvs/InsPLAD).
