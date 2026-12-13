# Guide d'intégration plugin serveur

<p align="left">
  <a href="./INTEGRATION.md">English</a> | <a href="./INTEGRATION.zh-CN.md">简体中文</a> | <strong>Français</strong> &nbsp;|&nbsp; <a href="./README.fr.md">Retour au README</a>
</p>

Compatible avec tout serveur Minecraft (Paper, Spigot, Fabric, Nukkit, PocketMine, Go, etc.). Ce document regroupe l'ensemble des conventions d'unités, les formules exactes des 84/98 caractéristiques et la logique de décision afin de servir directement de spécification technique pour le développement de votre plugin.

> **Contexte d'entraînement** : les poids de ce dépôt sont principalement entraînés sur des serveurs PvP en production accueillant un **public fortement mixte (tactile, clavier/souris et manette)**, couvrant MCPE/Bedrock `0.12 ~ 26.x` ainsi que MCJE `1.7.2+`. Les modèles tolèrent donc nativement le tapotement tactile, la rotation à la manette, les mouvements brusques à la souris ainsi que la gigue protocolaire inter-versions ou liée aux proxies. Que vous les déployiez sur un serveur cross-play ou exclusivement PC, il est conseillé de commencer en mode observation (journaux uniquement) avant d'ajuster vos seuils.

## 1. Architecture générale

- Maintenir sur le thread principal un tampon circulaire (*ring buffer*) des `80 derniers ticks` (4 secondes) pour chaque joueur ; **ne jamais exécuter l'inférence sur le thread principal**.
- Tous les `40 ticks` (2 secondes, pas `stride = 40`), copier la matrice flottante et la transmettre à un thread d'inférence asynchrone ou à un processus externe :
  - **Modèles Legacy 84 dim.** (`PRC-0.5.5` / `PRISM-0.7.x`) : tenseur d'entrée `[B, 80, 84]` (`float32`) ;
  - **Modèles 98 dim.** (`PRISM-Open-2.6-Plus1` mono-cœur / `Spectra-Open-3.2.1` DualCore + Swarm) : tenseur d'entrée `[B, 80, 98]` (`float32`). `Spectra-Open-3.2.1` prend en outre en charge l'affinage inter-fenêtres `Swarm-320t` sur une séquence allant jusqu'à 7 fenêtres consécutives (`320 ticks`).
- Le modèle renvoie `green_logit`, d'où la probabilité de comportement légitime `p_green = sigmoid(green_logit)` (plus elle est proche de `1`, plus le joueur paraît légitime ; plus elle est proche de `0`, plus l'anomalie est marquée).

## 2. Conventions d'unités et de repère (essentiel)

Respectez scrupuleusement les unités ci-dessous lors de l'implémentation : toute incohérence d'unité provoquera directement des faux positifs.

| Grandeur physique | Unité et convention |
| --- | --- |
| Coordonnées et distances | `blocks` (blocs / mètres), position prise aux pieds du joueur `(x, y, z)` |
| Vitesses et recul (KB) | **`blocks / tick`** (à 20 TPS, soit `blocks/s ÷ 20` ; sprint standard ≈ `0.28`, recul horizontal classique ≈ `0.35 ~ 0.45`) |
| Orientation et angles | **`degrés`** ; `pitch ∈ [-90, +90]` (négatif vers le haut, positif vers le bas) |
| Vecteurs de base d'orientation | Convention Yaw de Minecraft : avant `f = (-sin(yaw), cos(yaw))`, droite `r = (cos(yaw), sin(yaw))` |
| Coordonnées relatives | `relative_forward = dot(target - self, f)`, `relative_strafe = dot(target - self, r)`, `relative_y = target_y - self_y` |
| Booléens / indicateurs | `0.0` ou `1.0` ; remplir les valeurs manquantes et les frames sans événement par `0.0` ; **`NaN` / `Inf` strictement interdits** |
| Vie / latence / TPS | `health ∈ [0, 20]` (demi-cœurs), `ping_ms` (millisecondes), `tps ∈ [0, 20]` |

## 3. Les 4 catégories d'événements à collecter

1. **Déplacement et vue** : enregistrer à chaque tick `x, y, z, yaw, pitch, on_ground, sprinting, ping_ms, tps`. Sur les ticks sans paquet de mouvement, réutiliser la position précédente et incrémenter `packet_gap_ticks`.
2. **Attaques et coups portés** : suivre l'adversaire actif `target` (priorité au dernier adversaire engagé, sinon le joueur le plus proche), `attack_attempt`, `accepted_hit` ainsi que la distance du coup.
3. **Dégâts reçus et recul** : enregistrer le nombre de ticks écoulés depuis le dernier coup subi `last_hurt_age_ticks`, le déplacement post-impact `post_hurt_motion_{x,y,z}` et le recul théorique appliqué par le serveur `expected_kb_h/v`.
4. **Interactions de base** : compter les poses de blocs, cassages de blocs, utilisations d'objets, changements de slot ainsi que l'encodage *one-hot* de la catégorie d'objet tenu en main.

## 4. Ordre des caractéristiques d'entrée

### 4.1 Socle 84 dimensions (commun à Legacy et Spectra, correspondant à `FEATURE_NAMES_84`)

| Indices | Groupe | Champs et calcul |
| --- | --- | --- |
| `0..18` | Cinématique et position relative | `distance_to_target`, `relative_{forward,strafe,y}`, `yaw_error_to_target`, `pitch`, `yaw_delta`, `pitch_delta`, `horizontal_speed`, `vertical_speed`, `{self,target}_{forward,strafe}_speed`, `on_ground`, `target_on_ground`, `sprinting`, `health`, `target_health` |
| `19..36` | Combat et réseau | `attack_attempt`, `accepted_hit`, `hit_{distance,horizontal_distance,vertical_delta,vertical_abs}`, `last_{attack,hurt}_age_ticks`, `post_hurt_motion_{x,y,z}`, `packet_gap_ticks`, `ping_ms`, `tps`, `{block_place,block_break,use_item,held_change}_count` |
| `37..61` | Agrégats de fenêtre (répliqués sur les 80 frames) | `agg_accepted_hit_{count,ratio}`, `agg_hit_distance_{median,p75,p90,p95,p99,max}`, `agg_hit_horizontal_distance_{median,p95,max}`, `agg_hit_vertical_abs_{median,p95,max}`, `agg_hit_distance_over_{3_0,3_2,3_5,3_7,4_0}_ratio`, `agg_distance_median`, `agg_horizontal_speed_p95`, `agg_{block_place,block_break,use_item,held_change}_count` |
| `62..71` | Catégorie d'objet tenu (One-Hot) | `held_{none,weapon,tool,heal,block,bucket,rod,bow,projectile,web}` |
| `72..83` | Alignement du recul et accélérations | `expected_kb_{h,v,known}`, `kb_ratio_{h,v}`, `kb_motion_align`, `speed_accel_{h,v}`, `yaw_accel`, `pitch_accel`, `aim_error_delta`, `agg_kb_ratio_h_median` |

Formules dérivées clés (`72..83`) :
- Calculer les ratios de recul uniquement pendant la fenêtre `1 <= last_hurt_age_ticks <= 6` (sinon fixer à `0.0`) :
  - `kb_ratio_h = clamp(horizontal_speed / max(expected_kb_h, 0.05), 0.0, 4.0)`
  - `kb_ratio_v = clamp(vertical_speed / max(expected_kb_v, 0.05), -2.0, 4.0)`
  - `kb_motion_align = clamp(-((sf * rf + ss * rs) / (hypot(sf, ss) * hypot(rf, rs))), -1.0, 1.0)` (positif si le joueur recule dans le sens du recul ; négatif s'il avance contre le recul)
- Différences finies : `speed_accel_{h,v} = speed[t] - speed[t-1]`, `yaw_accel = yaw_delta[t] - yaw_delta[t-1]`, `pitch_accel = pitch_delta[t] - pitch_delta[t-1]`, `aim_error_delta = |yaw_error[t]| - |yaw_error[t-1]|`.
- Si le serveur ne fournit pas un `expected_kb` exact, il suffit de mettre `expected_kb_known` et les champs `kb_*` à `0.0`.

### 4.2 Extension 14 dimensions (`84..97`, commune à `PRISM-Open-2.6-Plus1` et `Spectra-Open-3.2.1`, correspondant à `FEATURE_NAMES_98`)

Ces 14 caractéristiques se déduisent de manière entièrement déterministe des 84 premières dimensions et de l'historique serveur des 4 derniers ticks, **sans aucun champ protocolaire supplémentaire côté client** :

| Indices | Nom du champ | Définition géométrique exacte |
| --- | --- | --- |
| `84` | `eye_aabb_dist` | Distance euclidienne entre la hauteur des yeux de l'attaquant (`+1.62`) et la boîte cylindrique de la cible (rayon `0.30`, hauteur `1.80`) : `dh = max(0, hypot(rf, rs) - 0.30)`, `dy = max(0, ry - 1.62, -0.18 - ry)`, `min(20.0, hypot(dh, dy))` |
| `85` | `eye_aabb_hit_dist` | Vaut `eye_aabb_dist` sur les frames de coup validé (`accepted_hit == 1`), sinon `0.0` |
| `86` | `eye_aabb_hit_bt4` | Sur une frame de coup, minimum de `eye_aabb_dist` sur l'historique des **4 derniers ticks `[k-4, k]`** de la cible (compensation de latence) ; `0.0` hors coup |
| `87..89` | `agg_eye_aabb_bt4_{p95,max,over_3_0_ratio}` | P95, maximum et proportion `> 3.0` de `eye_aabb_hit_bt4` sur l'ensemble des coups de la fenêtre (répliqués sur les 80 frames) |
| `90` | `hit_ray_bt4_miss` | Sur une frame de coup, distance 3D minimale (plafonnée à `3.0`) entre le rayon de visée de l'attaquant (direction unitaire issue du `yaw` et du `pitch` sur `a ∈ [k-2, k+1]` avec interpolation linéaire du balayage inter-frames) et la boîte de collision élargie de la cible sur `[k-4, k]` (demi-largeur `0.35`, `y ∈ [ty - 1.67, ty + 0.23]`) ; `0.0` hors coup |
| `91` | `hit_yaw_err_abs` | Sur une frame de coup, minimum de `|yaw_error_to_target|` sur `a ∈ [k-2, k+1]` (`0.0` si deux frames consécutives changent de signe en franchissant `0°` ; plafonné à `180.0`) ; `0.0` hors coup |
| `92..97` | `agg_hit_ray_miss_{p90,max,over_0_25_ratio}`, `agg_hit_yaw_err_{p90,over_25_ratio}`, `agg_hit_ray_miss_median` | Statistiques de fenêtre sur tous les coups pour `hit_ray_bt4_miss` (seuil `> 0.25`) et `hit_yaw_err_abs` (seuil `> 25.0°`), répliquées sur les 80 frames |

## 5. Modes d'intégration de l'inférence

- **Service Python local résident (recommandé pour `Spectra-Open-3.2.1`)** : charger [`model.py`](./model.py) en mémoire dans un worker persistant ; le plugin envoie les tableaux de fenêtres de manière asynchrone via HTTP local ou socket Unix et appelle directement `model.score_sequence(x_seq)` pour récupérer les scores affinés `Swarm-320t`.
- **ONNX Runtime (recommandé pour les modèles Legacy 84 dim.)** : exécuter `python model.py <weights>.safetensors --export-onnx model.onnx`, puis charger directement le graphe ONNX en Java, Go, C++ ou Rust.
- **Intégration native** : réimplémenter la passe avant à partir de `model.py` ou intégrer LibTorch.

## 6. Recommandations de décision

### 6.1 `Spectra-Open-3.2.1` (`Swarm-320t` + décision séquentielle SPRT)

Mettre en cache jusqu'aux `K = 7` dernières fenêtres `[80, 98]` par joueur (`stride = 40`, soit `320 ticks / 16 secondes`). À chaque évaluation, appeler `swarm_logits, gate_logits = model.score_sequence(x_seq)`, extraire le dernier pas `q_lg = swarm_logits[-1]` et `g_lg = gate_logits[-1]`, puis alimenter l'accumulateur SPRT ci-dessous (les paramètres calibrés par défaut sont aussi stockés dans `__metadata__` des poids) :

```python
# Paramètres calibrés par défaut pour Spectra-Open-3.2.1 (test aveugle multi-plateforme : FPR=0.83%, F1=77.4%)
gate_green_logit = 7.0
drift = 0.50
decay_floor = -0.60
cap = 4.20
kick_thr = 7.50  # Pour les modes à fort recul (BuildUHC / canne à pêche), relâcher vers ~9.0

if g_lg >= gate_green_logit:
    sprt = max(0.0, sprt + decay_floor)
else:
    step = -q_lg - drift
    step = max(step, decay_floor) if step < 0.0 else min(step, cap)
    sprt = max(0.0, sprt + step)

if sprt >= kick_thr:
    # Déclencher une alerte haute confiance ou une expulsion (kick)
    pass
```

### 6.2 Garde-fous généraux

- **Ne jamais sanctionner sur une seule fenêtre** : utiliser un cumul VL multi-fenêtres avec décroissance pour les modèles Legacy (par ex. `VL += 1` si `p_green < 0.05`, `VL = max(0, VL - 0.35)` sur fenêtre saine, déclenchement à `VL >= 4`) ; utiliser l'accumulateur SPRT ci-dessus pour `Spectra`.
- **Filtrer les fenêtres inactives ou soumises à des impulsions externes** : ignorer les fenêtres hors combat ; exempter les modes Créatif/Spectateur, les téléportations et réapparitions récentes, les forces externes importantes (explosions, bâtons de recul, blocs de slime), les pics extrêmes de latence ainsi que les chutes de TPS serveur.
- **Déploiement progressif (shadow mode)** : lors de la mise en place, commencer en mode journalisation seule, calibrer `kick_thr` selon le recul et les modes de jeu de votre serveur, puis activer les sanctions automatiques.
