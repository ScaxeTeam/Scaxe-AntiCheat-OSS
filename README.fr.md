<p align="center">
  <img src="./assets/sac-logo.svg" alt="SAC — SCAXE AntiCheat Open Weights" width="260" />
</p>

<h1 align="center">Scaxe-AntiCheat-OSS</h1>

<p align="center">
  <a href="./README.md">English</a> | <a href="./README.zh-CN.md">简体中文</a> | <strong>Français</strong>
</p>

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/deed.fr">
    <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="Licence : CC BY-NC-SA 4.0" />
  </a>
</p>

<p align="center">
  Poids ouverts des modèles anti-triche comportementaux temporels SCAXE pour Minecraft (incluant la série Legacy <code>[B, 80, 84]</code> ainsi que les poids <code>PRISM-2.6 / Spectra-3.2.x</code> en <code>[B, 80, 98]</code>), produisant <code>green_logit</code> (<code>p_green = sigmoid(green_logit)</code>).<br />
  Entraînés principalement sur des données de serveurs PvP en production réunissant un <strong>public fortement mixte (tactile, clavier/souris et manette)</strong>, couvrant MCPE/Bedrock <code>0.12 ~ 26.x</code> et MCJE <code>1.7.2+</code>.
</p>

## Familles de modèles

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prc-logo.svg" alt="PRC" width="260" /><br />
      <strong>PRC</strong><br />
      <sub>Série Conformer dense (Legacy / Poids ouverts)</sub><br />
      <sub>Entrée 80 ticks / 84 dim. ; poids de référence dense 1M.</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prism-logo.svg" alt="PRISM" width="260" /><br />
      <strong>PRISM</strong><br />
      <sub>Série Sparse MoE (Legacy / Poids ouverts)</sub><br />
      <sub>Entrée 80 ticks / 84 et 98 dim. ; poids 97K / 4.8M / 5.0M.</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/spectra-logo-v2.svg" alt="Spectra" width="260" /><br />
      <strong>Spectra</strong><br />
      <sub>Génération active (Poids partiellement ouverts)</sub><br />
      <sub>Entrée 80 ticks / 98 dim. ; poids ouverts 3.2.1 / 3.2.2 publiés.</sub>
    </td>
  </tr>
</table>

## Différences avec un anti-triche par règles

| Critère | Anti-triche traditionnel (par règles) | Ce projet (modèles temporels connexionnistes) |
| --- | --- | --- |
| Logique de détection | Seuils écrits à la main, machines à états ou faux joueurs (honeypots) ciblant des signatures connues | Apprend la distribution physique des joueurs légitimes sur 80 ticks consécutifs et estime `p_green` |
| Triche discrète &amp; multi-plateforme | Les seuils unidimensionnels génèrent facilement faux positifs ou oublis selon le contrôleur et la latence | Analyse conjointement portée, rotation, recul (knockback) et latence en haute dimension, sensible aux réglages subtils et variantes |
| Cycle d'itération | Nécessite de patcher le code du plugin règle par règle face à chaque nouveau bypass | Ajoute des replays ciblés, réentraîne et remplace le fichier de poids sans modifier la logique principale du plugin |
| Domaine d'application | Excellent sur les invariants physiques stricts (traversée de blocs, paquets invalides, minage à travers les murs, scaffold hors combat) | Excellent en détection comportementale PvP en temps réel ; recommandé en complément des vérifications physiques de base côté serveur |

## Pourquoi cela fonctionne face aux triches

Il est facile de dissimuler une triche sur un seul indicateur (ex. portée à `3,15 m` ou recul à `85 %`), mais presque impossible de falsifier la **causalité physique couplée sur 4 secondes** :

- **Apprend la physique humaine plutôt qu'une liste noire de triches** : chaque fenêtre de 80 ticks capture conjointement déplacements, dynamique de visée, trajectoires de recul, rythme d'attaque et gigue réseau. Un vrai pic de lag laisse des traces cohérentes entre latence, écarts de paquets et rétro-calcul de distance ; une triche discrète brise ces corrélations même sans violer aucune règle isolée.
- **Experts MoE épars adaptés au multi-plateforme** : le routage `Top-2` SwiGLU laisse différents micro-experts spécialisés gérer le tactile, la souris, la manette et le haut ping sans brouiller les frontières — tout en gardant un coût CPU minuscule pour tenir 20 TPS en production.
- **Consensus multi-cœurs + mémoire 16–24 s + SPRT plafonné** : `Spectra` associe des cœurs spécialistes hétérogènes (spectre fréquentiel, modèle physique du monde, impulsions convolutives profondes) à un arbitre multi-fenêtres **Swarm Queen (`320t / 480t`)** et à un **SPRT à décroissance asymétrique**. Un incident de lag isolé reste strictement plafonné et revient à zéro, tandis qu'une triche soutenue ou intermittente accumule rapidement des preuves décisives.

Pour une explication à la fois accessible et directement reliée aux classes de [`model.py`](./model.py), consultez **[ARCHITECTURE.fr.md](./ARCHITECTURE.fr.md)** ([English](./ARCHITECTURE.md) | [简体中文](./ARCHITECTURE.zh-CN.md)).

<p align="center">
  <img src="./assets/anim-sprt-vs-rules.gif" alt="Pic de lag vs triche discrète SPRT" width="760" />
</p>

## Benchmarks

Tous les scores ci-dessous sont mesurés sur le même jeu de test aveugle multi-plateforme sans fuite de données (statistiques dédupliquées à l'échelle du match : verdicts VL multi-fenêtres par défaut pour les poids Legacy 84 dim., et verdicts SPRT / Swarm pour PRISM-2.6 et Spectra) :

| Modèle | Statut | Taux de faux positifs (FPR) | Rappel global (Recall) | Rappel contournements discrets / inédits | Précision | F1 global |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PRISM-Open-0.7.1-97K-A9.9K` | Ouvert | `2.77%` | `32.0%` | `36.7%` | `76.2%` | `45.1%` |
| `PRISM-Open-0.7.3-4.8M-A890K` | Ouvert | `1.39%` | `27.0%` | `13.3%` | `84.4%` | `40.9%` |
| `PRISM-Open-2.6-Plus1-5.0M-A1.06M` | **Ouvert** | `4.16%` | `66.0%` | `36.7%` | `81.5%` | `72.9%` |
| `Spectra-Open-3.2.1-15.7M-A4.2M` | **Ouvert** | `0.83%` | `65.0%` | `36.7%` | `95.6%` | `77.4%` |
| `Spectra-Open-3.2.2-15.1M-A3.7M` | **Ouvert** | `0.55%` | `73.0%` | `56.7%` | `97.3%` | `83.4%` |
| `Spectra-3.3` | Propriétaire | `1.66%` | `74.0%` | `63.3%` | `92.5%` | `82.2%` |
| `Spectra-3.4` | Propriétaire | `1.11%` | `71.0%` | `56.7%` | `94.7%` | `81.1%` |
| `Spectra-3.5` | Propriétaire | `2.49%` | `79.0%` | `76.7%` | `89.8%` | `84.0%` |
| `Spectra-3.5.1` | Propriétaire | **`0.28%`** | `77.0%` | `80.0%` | `98.7%` | `86.5%` |
| `Spectra-4` | Propriétaire | **`0.28%`** | **`85.0%`** | **`90.0%`** | **`98.8%`** | **`91.4%`** |

> **Note** : `Spectra-Open-3.2.2-15.1M-A3.7M` est basé sur `Spectra-Open-3.2.1` et distillé depuis `Spectra-4.1` (une mise à jour post-entraînement de `Spectra-4`).

<p align="center">
  <img src="./assets/anim-evolution.gif" alt="Évolution de PRISM à Spectra-4" width="760" />
</p>

## Poids ouverts

| Fichier de poids | Série | Entrée | Architecture | Paramètres totaux | Paramètres actifs | SHA-256 |
| --- | --- | :---: | --- | ---: | ---: | --- |
| [`Spectra-Open-3.2.2-15.1M-A3.7M.safetensors`](./Spectra-Open-3.2.2-15.1M-A3.7M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) | `15,120,371` | `3,656,743` | `fb887da4fefbac27b51849f2cc0f3acbb3eaa8f7df8a5815504e5e707770a85f` |
| [`Spectra-Open-3.2.1-15.7M-A4.2M.safetensors`](./Spectra-Open-3.2.1-15.7M-A4.2M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) + `Swarm-320t (0.57M)` | `15,685,973` | `4,222,345` | `ac1a83068106d0c2827430cad42cbf9dc4d594213ff0f08517951a2b6657e383` |
| [`PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors`](./PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors) | PRISM | `80×98` | Split-Head RoPE+RelBias SwiGLU MoE (`d=128, C=5, A=2, E=22, top_k=2`) | `4,971,972` | `1,057,072` | `c4de55a3b3ca222e5a87e7a1d3d7d41068a77bb8eee2b1534916ae5b551bcdda` |
| [`PRISM-Open-0.7.3-4.8M-A890K.safetensors`](./PRISM-Open-0.7.3-4.8M-A890K.safetensors) | PRISM | `80×84` | Conformer-MoE (`d=128, L=5, H=8, E=22, top_k=2`) | `4,838,844` | `883,624` | `268bb52945778e5c9e3ff4e042cd85e04774696d376bea21b97eddb27db5a87b` |
| [`PRISM-Open-0.7.1-97K-A9.9K.safetensors`](./PRISM-Open-0.7.1-97K-A9.9K.safetensors) | PRISM | `80×84` | Nano Conformer Micro-MoE (`d=20, L=3, H=2, E=54, top_k=2`) | `96,612` | `9,928` | `e6cc2b369245be5cfcf391ffe869c8d2277bfeeabb1adc17e0f75324694dd89d` |
| [`PRC-Open-0.5.5-1M.safetensors`](./PRC-Open-0.5.5-1M.safetensors) | PRC | `80×84` | Conformer (`d=192, L=4, H=8`) | `983,546` | `983,546` | `91afc7bbaf9c195f39eb6c883f15d9de54d5e7735ace9493e11852a55af9692d` |

## Inférence et export

Dépendances : `torch`, `numpy` ([`model.py`](./model.py) intègre son propre lecteur `.safetensors` FP32/FP16, le paquet externe `safetensors` n'est pas nécessaire).

```bash
python model.py Spectra-Open-3.2.1-15.7M-A4.2M.safetensors
python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors --export-onnx prism_073.onnx
```

```python
import torch
from model import load_model, predict_green_prob

# 1) Spectra-Open-3.2.1 (80×98 : fusion DualCore mono-fenêtre ou inférence séquentielle Swarm-320t)
model, _ = load_model("Spectra-Open-3.2.1-15.7M-A4.2M.safetensors")
x_seq = torch.zeros(6, 80, 98, dtype=torch.float32)  # 6 fenêtres consécutives
p_single = predict_green_prob(model, x_seq)          # Probabilité fusionnée DualCore par fenêtre [6]
swarm_logits, gate_logits = model.score_sequence(x_seq)  # Logits affinés inter-fenêtres Swarm-320t [6]

# 2) Modèles Legacy (80×84)
legacy, _ = load_model("PRISM-Open-0.7.3-4.8M-A890K.safetensors")
p_green = predict_green_prob(legacy, torch.zeros(1, 80, 84, dtype=torch.float32)).item()
```

## Intégration plugin

Voir [INTEGRATION.fr.md](./INTEGRATION.fr.md) ([English](./INTEGRATION.md) | [简体中文](./INTEGRATION.zh-CN.md)).

## Licence

Ce dépôt est distribué sous licence **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.fr)** (Attribution - Pas d'Utilisation Commerciale - Partage dans les Mêmes Conditions 4.0 International). Voir [`LICENSE`](./LICENSE) pour les détails :

- **Attribution (BY)** : toute redistribution ou œuvre dérivée doit créditer **SCAXE Team** et inclure un lien vers ce dépôt.
- **Pas d'Utilisation Commerciale (NC)** : toute utilisation commerciale est interdite.
- **Partage dans les Mêmes Conditions (SA)** : toute œuvre dérivée doit être partagée sous la même licence **CC BY-NC-SA 4.0**.
