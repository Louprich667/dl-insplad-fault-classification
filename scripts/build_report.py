import base64
from io import BytesIO

import pandas as pd
from PIL import Image

from src.config import RESULTS_DIR


def img_tag(name: str, max_width: int = 1300) -> str:
    path = RESULTS_DIR / name
    if not path.exists():
        return f"<p><em>Figure manquante : {name}</em></p>"
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            ratio = max_width / im.width
            im = im.resize((max_width, int(im.height * ratio)), Image.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=82)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{data}" alt="{name}">'


def test_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "final_test_table.csv")
    return df.to_html(index=False, border=0, classes="tbl", float_format=lambda v: f"{v:.3f}")


CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#222;line-height:1.55}
h1{border-bottom:3px solid #1f5fa8;padding-bottom:8px}
h2{color:#1f5fa8;margin-top:42px;border-bottom:1px solid #ddd;padding-bottom:4px}
h3{margin-top:26px}
img{max-width:100%;border:1px solid #ddd;border-radius:4px;margin:10px 0}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}
th,td{border:1px solid #ccc;padding:6px 8px;text-align:left}
th{background:#eef3fa}
.ok{color:#1a7f37;font-weight:bold}
.partial{color:#b26b00;font-weight:bold}
.no{color:#c0392b;font-weight:bold}
.box{background:#f6f8fa;border-left:4px solid #1f5fa8;padding:10px 14px;margin:14px 0}
.warn{background:#fff8e6;border-left:4px solid #e0a800;padding:10px 14px;margin:14px 0}
code{background:#f0f0f0;padding:1px 5px;border-radius:3px}
"""


def build_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>Projet DL — InsPLAD — Point d'avancement</title>
<style>{CSS}</style></head><body>

<h1>Projet Deep Learning — Classification de défauts sur lignes électriques (InsPLAD)</h1>
<p><strong>Yassine</strong> — M2 Électronique &amp; Télécommunications, ISIB — Cours de Deep Learning (G. Le Vaillant)<br>
Point d'avancement pour retour de l'enseignant.</p>

<div class="box">
<strong>Problème :</strong> à partir d'imagettes de composants de lignes haute tension découpées dans des photos de drone
(InsPLAD-fault, partie <em>supervised fault classification</em>), classer chaque composant en
<code>good</code>, <code>rust</code>, <code>missing-cap</code> ou <code>bird-nest</code>.<br>
<strong>Données utilisées :</strong> 9 122 images originales (5 types de composants), split 70/15/15 groupé par photo de drone.<br>
<strong>Matériel :</strong> entraînement local sur GPU NVIDIA RTX 5060 Laptop (8 Go), PyTorch 2.11 + CUDA 12.8.
</div>

<h2>1. Suivi des conseils donnés au cours</h2>
<table>
<tr><th>Conseil</th><th>Statut</th><th>Ce qui a été fait</th></tr>
<tr><td>Monter Google Drive comme volume (ne pas retélécharger les données à chaque VM)</td>
<td class="partial">Prévu (secours)</td>
<td>Je travaille en local sur mon GPU, donc pas de VM détruite. Pour Colab en secours : notebook <code>00_colab_setup.ipynb</code>
qui monte le Drive, copie le zip sur le disque de la VM et le dézippe ; <code>config.py</code> détecte automatiquement local / Colab.</td></tr>
<tr><td>Extraire l'histogramme des classes</td><td class="ok">Fait</td>
<td>Histogramme par composant et par classe, en distinguant images originales et copies pré-augmentées (section 2).</td></tr>
<tr><td>Commencer par un petit modèle sur les données les plus faciles</td><td class="ok">Fait</td>
<td>Petit CNN (3 couches conv., 94 k paramètres) sur un seul composant, en binaire (<code>glass-insulator</code> : good vs missing-cap) :
vérification de la loss initiale, sur-apprentissage d'un batch, puis entraînement court (section 3).</td></tr>
<tr><td>Suivre les courbes d'apprentissage</td><td class="ok">Fait</td>
<td>Loss et métriques train/validation affichées par <code>print</code> à chaque époque, sauvegardées dans un CSV par expérience,
puis tracées dans un notebook (matplotlib). Weights &amp; Biases n'est pas encore branché.</td></tr>
<tr><td>Réfléchir à la taille des entrées</td><td class="ok">Fait</td>
<td>Distribution des tailles mesurée (médiane ≈ 400×400 px, images carrées) → choix 224×224 ; impact testé en 64, 128 et 224 px (section 5).</td></tr>
</table>

<h2>2. Exploration des données et histogramme</h2>
{img_tag("eda_class_distribution.png")}
<ul>
<li>Le zip contient 11 525 images, mais les défauts du <code>train</code> fourni sont <strong>déjà augmentés ×10</strong> par les auteurs
(fichiers <code>_0</code> à <code>_8</code>). Il reste <strong>9 122 images originales</strong>.</li>
<li><strong>Déséquilibre extrême</strong> : <code>good</code> 8 709 (95,5 %), <code>rust</code> 256, <code>missing-cap</code> 99, <code>bird-nest</code> 58.</li>
<li>Le split train/val fourni n'a pas de test et mélange des imagettes d'une même photo de drone → j'ai refait un split
<strong>stratifié et groupé par photo</strong> (aucune photo commune entre train, val et test), figé dans un CSV et réutilisé partout.</li>
<li>Biais repéré : pour 3 composants, les images <code>good</code> viennent de vols 2020 et les <code>rust</code> de vols 2021.</li>
</ul>
{img_tag("eda_sample_grid.png", 900)}

<h2>3. Premier modèle : vérification de la chaîne</h2>
<p>Sous-problème choisi : <code>glass-insulator</code> (720 good / 99 missing-cap). C'est le composant qui a le plus d'exemples
de défaut, avec un défaut net et les deux classes prises la même année (pas de biais 2020/2021).</p>
<ul>
<li>Loss initiale = 0,690, cohérente avec ln(2) = 0,693 pour 2 classes.</li>
<li>Sur-apprentissage d'un seul batch de 16 images : loss 0,0002, accuracy 100 % → les gradients circulent correctement.</li>
<li>Entraînement court (15 époques) : macro-F1 validation = 0,82.</li>
</ul>
{img_tag("fig1_sanity_curves.png")}

<h2>4. Expériences sur le problème complet (4 classes)</h2>
<div class="box">Métriques : <strong>macro-F1</strong> et <strong>balanced accuracy</strong> (l'accuracy seule est trompeuse :
prédire toujours <code>good</code> donne 95 % d'accuracy mais 0,24 de macro-F1). Tous les choix sont faits sur la validation ; le test n'est utilisé qu'une seule fois à la fin.</div>

<h3>4.1 Architectures</h3>
<p>MLP sur l'image aplatie (19,3 M paramètres), petit CNN maison (94 k), ResNet-18 pré-entraîné ImageNet gelé (seule la dernière couche est entraînée) et fine-tuné.</p>
{img_tag("fig2_architectures.png")}
<p>Le MLP sur-apprend fortement (F1 train 0,95 / val 0,51). Le CNN obtient le même score avec 200× moins de paramètres.
Le pré-entraînement fait la plus grosse différence (val 0,86 gelé, 0,89 fine-tuné).</p>

<h3>4.2 Régularisation (ResNet-18 fine-tuné)</h3>
{img_tag("fig3_regularization.png")}
<p>Sans régularisation, F1 train = 1,00 dès l'époque 6. L'augmentation de données (0,900) et le dropout (0,896) réduisent l'écart
train/val ; un weight decay trop fort (0,01) déstabilise l'apprentissage (0,838).</p>

<h3>4.3 Taille des données (10 / 25 / 50 / 100 % du train)</h3>
{img_tag("fig4_data_size.png")}
<p>Avec 10 % du train, ResNet-18 pré-entraîné (0,75) dépasse déjà le CNN entraîné sur 100 % (0,51).</p>

<h2>5. Qualité des données et taille des entrées</h2>
{img_tag("fig5_data_quality.png")}
<ul>
<li>Bruit gaussien ou flou sur le train seulement : la validation (images propres) chute à ≈ 0,55 (décalage de distribution).</li>
<li>Résolution : 64 px perd les petits défauts (0,71) ; 128 px (0,89) est aussi bon que 224 px.</li>
<li>Labels bruités (10 % / 30 %) : le réseau apprend d'abord les vrais motifs puis mémorise les erreurs → l'early stopping est essentiel.</li>
</ul>

<h2>6. Déséquilibre des classes</h2>
{img_tag("fig6_imbalance.png")}
<p>La loss pondérée sur ResNet-18 donne la meilleure balanced accuracy (0,94 en validation).</p>

<h2>7. Évaluation finale sur le test (1 368 images, utilisé une seule fois)</h2>
{test_table()}
{img_tag("fig7_final_test_comparison.png")}
{img_tag("cm_25_imb_resnet_weighted_test.png", 700)}
<p>Meilleur modèle : <strong>ResNet-18 fine-tuné + loss pondérée</strong> — macro-F1 0,86, balanced accuracy 0,89.
<code>missing-cap</code> reste la classe la plus difficile (F1 0,51).</p>

<h2>8. Limites et suites envisagées</h2>
<div class="warn">
<ul>
<li>Très peu de défauts dans val/test (ex. 8 <code>bird-nest</code> en test) → résultats bruités : l'augmentation était la meilleure en validation mais pas en test.
Prochaine étape : répéter les expériences clés avec 3 seeds (moyenne ± écart-type).</li>
<li>Biais 2020/2021 entre <code>good</code> et <code>rust</code> : le modèle pourrait exploiter la lumière ou la saison plutôt que la rouille.</li>
<li>Données d'une seule compagnie au Brésil : généralisation à d'autres réseaux non garantie.</li>
<li>Tâche de <strong>classification</strong> d'imagettes déjà découpées : pas de détection ni de segmentation (la localisation fait partie de InsPLAD-det, non utilisé).</li>
</ul>
</div>

<h2>Questions pour l'enseignant</h2>
<ol>
<li>Le choix d'un modèle global à 4 classes vous convient-il, ou préférez-vous un modèle par composant ?</li>
<li>Faut-il approfondir le biais 2020/2021 (par ex. en n'utilisant que les composants sans biais) ?</li>
<li>Quelle partie dois-je développer en priorité pour la remise finale ?</li>
</ol>

</body></html>"""


def main():
    out = RESULTS_DIR / "rapport_avancement_InsPLAD.html"
    out.write_text(build_html(), encoding="utf-8")
    print("Report saved:", out, "|", round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
