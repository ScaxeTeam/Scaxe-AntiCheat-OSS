# Comment fonctionnent PRISM & Spectra

<p align="left">
  <a href="./ARCHITECTURE.md">English</a> | <a href="./ARCHITECTURE.zh-CN.md">简体中文</a> | <strong>Français</strong> &nbsp;|&nbsp; <a href="./README.fr.md">Retour au README</a>
</p>

Ce document explique comment **PRC**, **PRISM** et **Spectra** détectent les triches en combat — conçu pour être clair et intuitif pour les administrateurs et joueurs, tout en reliant directement chaque mécanisme aux classes exactes de [`model.py`](./model.py) pour les ingénieurs ML et développeurs de plugins.

> **Périmètre open-source** : les poids ouverts (`PRC-0.5.5`, `PRISM-0.7.x`, `PRISM-2.6-Plus1`, `Spectra-Open-3.2.1`) sont détaillés jusqu'aux noms de classes exacts dans `model.py`. Les générations propriétaires (`Spectra-3.5.1`, `Spectra-4`) sont présentées au niveau architectural sans divulguer les schémas de télémétrie privés ni les recettes d'entraînement internes.

---

## 1. L'idée centrale : apprendre « à quoi ressemble la physique humaine »

Les anti-triches classiques fonctionnent comme une **liste de symptômes interdits** :
- *« Si la distance d'attaque > 3,05 m → alerte Reach. »*
- *« Si le saut de yaw > 60° à l'impact → alerte KillAura. »*
- *« Si le recul < 50 % → alerte Velocity. »*

Sur un serveur mixte moderne (tactile + clavier/souris + manette, de MCPE/Bedrock `0.12 ~ 26.x` à MCJE `1.7.2+`, sur de vrais réseaux résidentiels), ces seuils unidimensionnels se heurtent à un mur :
- Assouplir les seuils pour éviter de sanctionner les joueurs mobiles ou un pic de latence de 150 ms → les triches discrètes (`3,15 m` de portée, `85 %` de recul, aim-assist doux) passent sans encombre.
- Durcir les seuils pour attraper les triches discrètes → les joueurs légitimes se font expulser en plein combat.

**PRISM et Spectra inversent l'approche.** Au lieu d'énumérer des signatures de triche, le modèle lit **80 ticks consécutifs (4,0 secondes à 20 TPS)** de physique de combat synchronisée — déplacements, géométrie relative, dynamique de visée, réponse au recul (knockback), rythme des coups et gigue réseau — et apprend la distribution conjointe du **jeu humain légitime**. Il renvoie un unique scalaire :

```text
green_logit  --->  p_green = sigmoid(green_logit) ∈ (0, 1)
                   (~1,0 = parfaitement légitime, ~0,0 = physiquement anormal)
```

Pourquoi la modélisation conjointe en haute dimension fonctionne-t-elle tellement mieux ? Parce que chez un vrai joueur, un pic de ping, une trajectoire de recul, un flick souris ou un tap tactile **obéissent toujours à une causalité physique couplée** :
- Un coup légitime à `3,15 m` pendant un pic de ping à 120 ms laisse une trace cohérente simultanément dans `ping_ms`, `packet_gap_ticks`, la vitesse de recul de la cible et la distance rétro-calculée sur 4 ticks (`eye_aabb_hit_bt4`).
- Un Reach discret à `3,15 m` ou un Aimbot doux rompt ces corrélations inter-canaux — même lorsqu'aucun axe isolé ne dépasse une règle statique évidente.

<p align="center">
  <img src="./assets/anim-physics-coupling.gif" alt="Rétro-calcul lag vs Reach" width="760" />
</p>

---

## 2. Pipeline d'inférence de bout en bout

Aucun réseau de neurones ne s'exécute jamais sur le thread principal du serveur :

<p align="center">
  <img src="./assets/anim-pipeline.gif" alt="Pipeline Spectra de bout en bout" width="760" />
</p>

```text
[Thread principal du serveur (20 TPS)]
  └─ Tampon circulaire de 80 ticks (4,0 s) par joueur
       └─ Tous les 40 ticks (pas de 2,0 s), copie d'une matrice float32 [80, D] hors thread
            │
            ▼
[Moteur d'inférence asynchrone (Python / ONNX / extension C++ native)]
  ├─ Étape 1 : Cœur(s) spécialiste(s) mono-fenêtre
  │    ├─ PRC / PRISM : 1 cœur ──► green_logit de la fenêtre
  │    └─ Spectra :     2 à 3 cœurs hétérogènes (Conseil) ──► embeddings + logits
  │
  ├─ Étape 2 : Swarm Queen multi-fenêtres (Spectra uniquement)
  │    └─ Lit les K dernières fenêtres glissantes (7 fenêtres = 320t / 16 s en 3.2.1 ;
  │       jusqu'à 11 fenêtres = 480t / 24 s en 3.5+ / 4) ──► logit raffiné sur la séquence
  │
  └─ Étape 3 : Accumulateur SPRT à décroissance asymétrique
       └─ Plafonne l'impact d'une seule fenêtre, décroît sur les fenêtres légitimes
          et n'alerte / n'expulse que lorsque des preuves soutenues franchissent le seuil
```

---

## 3. Dans les coulisses de l'architecture (intuition + mécanique exacte)

Voici chaque brique majeure présente dans [`model.py`](./model.py), du bas vers le haut.

### 3.1 Frontal physique & embeddings numériques (`_PhysicsStemV2` / `_PhysicsStemV3`)
- **Intuition** : Pour une couche linéaire ordinaire, `2,98 m` et `3,12 m` sont presque identiques, alors que `3,00 m` est une frontière physique nette dans Minecraft. Le frontal physique agit comme des instruments de mesure calibrés avant que le cœur du modèle n'analyse la scène.
- **Mécanique** :
  - Standardisation par canal (`in_mean`, `in_inv_std`) pour homogénéiser les échelles (`ping_ms` en centaines vs vitesse à `0,28 bloc/tick`).
  - **Embeddings numériques continus (type PLE)** : projettent les scalaires sur des bases non linéaires riches afin de rendre les frontières physiques nettes séparables dès les premières couches.
  - Dans `Spectra-Open-3.2.1`, **`_PhysicsStemV2`** (cœur `PhysFFT`) extrait en plus l'**énergie spectrale fréquentielle (FFT)** sur la fenêtre de 80 ticks pour révéler les périodicités artificielles de clic ou de strafe, tandis que **`_PhysicsStemV3`** (cœur `WorldPhys`) coopère avec un prédicteur physique interne.

### 3.2 Convolution locale + Attention à têtes scindées (`_DenseResConvSiLU` + `_SplitHeadRoPERelBiasAttn`)
- **Intuition** : Deux échelles temporelles coexistent en permanence durant un combat :
  1. **Micro-mécanique (1 à 5 ticks)** : le joueur a-t-il réellement reçu le recul 2 ticks après l'impact ? Le pitch a-t-il sauté de 80° en une seule frame de 50 ms ?
  2. **Macro-rythme (1 à 4 secondes)** : l'enchaînement strafe / visée / cadence de frappe correspond-il à la coordination humaine ?
- **Mécanique** :
  - Des **convolutions temporelles résiduelles** captent d'abord les dérivées locales et micro-impulsions.
  - L'**Attention Split-Head** (introduite dans `PRISM26SplitHeadMoE` et héritée par tous les cœurs `Spectra`) divise les têtes en deux rôles :
    - **Têtes RoPE** pour le rythme global et les relations de phase sur 4 secondes ;
    - **Têtes à biais relatif appris (RelBias)** pour les décalages causaux exacts (ex. *coup reçu au tick `t`* → *réponse de recul aux ticks `t+1 .. t+6`*).

### 3.3 Mélange d'experts épars SwiGLU (`_SwiGLUBias` + routage `Top-2`)
- **Intuition** : Un joueur tactile sur téléphone, un joueur clavier/souris qui flick et un joueur à ping élevé projeté en l'air produisent des motifs radicalement différents. Le **MoE épars** entraîne **des dizaines de sous-cerveaux spécialisés (« experts »)** et n'active à chaque tick que les **2 experts les plus pertinents**.
- **Mécanique** :
  - Un routeur léger choisit **`top_k = 2`** experts SwiGLU parmi `E` (`20 ~ 54`), complétés par un FFN partagé sur les générations récentes.
  - Résultat : énorme capacité de représentation à coût CPU minuscule — `PRISM-Open-2.6-Plus1` totalise **`5,0 M`** paramètres pour seulement **`1,06 M`** actifs ; `Spectra-Open-3.2.1` totalise **`15,7 M`** pour **`4,2 M`** actifs.

<p align="center">
  <img src="./assets/anim-moe-routing.gif" alt="Routage MoE épars Top-2" width="760" />
</p>

### 3.4 Flux résiduels multiples, profondeur bouclée & modèle du monde (`_MHCStreamMixer`, `_SpectraLoopCore`, `_LegitWorldModel`)
- **Intuition** : Une passe unique peut manquer des contradictions subtiles qui n'apparaissent qu'en recoupant plusieurs indices sur plusieurs étapes de raisonnement.
- **Mécanique** (dans `Spectra-Open-3.2.1` et `Spectra-3.x`) :
  - **`_MHCStreamMixer` (`mHC-4`)** maintient des flux résiduels parallèles afin d'éviter que le contexte global n'écrase les signaux géométriques fins.
  - **Attention bouclée (`_SpectraLoopCore`)** réapplique le bloc de raisonnement `loop_steps` fois à poids partagés pour gagner en profondeur sans gonfler le fichier de poids.
  - **`_LegitWorldModel`** prédit la transition physique légitime au tick suivant ; l'écart entre prédiction et réalité fournit un signal direct d'anomalie physique.

### 3.5 Conseil multi-cœurs hétérogène (`SpectraDualCoreSwarm` → TriCore `Spectra-4`)
- **Intuition** : Plutôt que de faire confiance à un seul juge, **Spectra réunit plusieurs architectures volontairement différentes** :
  - **`Spectra-Open-3.2.1` (DualCore)** : **`PhysFFT` (7,0 M)** analyse temps + spectre fréquentiel, tandis que **`WorldPhys` (8,1 M)** analyse la cinématique + la cohérence du modèle du monde.
  - **`Spectra-4` (TriCore, propriétaire)** : deux cœurs de raisonnement bouclé profond (**Titan + Omni**) s'occupent de la cohérence globale, complétés par un **troisième cœur convolutif profond sans boucle (PulseV2)** dédié aux à-coups instantanés d'un seul tick, aux micro-rafales d'aimbot et aux anomalies fines d'intervalles de paquets.
- **Pourquoi l'hétérogénéité paie** : un style légitime inhabituel trompe très rarement trois architectures distinctes à la fois, alors qu'une vraie triche laisse des traces sur plusieurs axes.

### 3.6 Arbitre multi-fenêtres `Swarm` Queen (`_SwarmQueen`)
- **Intuition** : 4 secondes ne suffisent pas sur les cas limites — un joueur légitime peut subir un bref pic de lag isolé, tandis qu'un tricheur discret peut activer sa triche par intermittence.
- **Mécanique** :
  - Le moteur conserve les **`K` derniers embeddings de fenêtres** par joueur (`K = 7` soit **`320 ticks / 16 s`** en `3.2.1` ; jusqu'à `K = 11` soit **`480 ticks / 24 s`** en `3.5+ / 4`).
  - Un Transformer compact (**Swarm Queen**) applique une attention *entre fenêtres* pour distinguer un pic isolé entouré de jeu propre d'un comportement tricheur récurrent.

<p align="center">
  <img src="./assets/anim-swarm-memory.gif" alt="Fenêtre unique vs mémoire Swarm" width="760" />
</p>

### 3.7 SPRT à décroissance asymétrique (pourquoi un lag isolé n'expulse jamais)
- **Intuition** : Voyez le **SPRT** comme un **registre de preuves avec plafond par transaction** :
  - Une fenêtre suspecte ne peut ajouter **au maximum que `cap`** points — strictement insuffisant pour expulser sur un seul incident isolé (tremplin, pic de ping, combo bizarre).
  - Chaque fenêtre légitime fait redescendre le score (`decay_floor < 0`) vers `0`.
  - Une triche soutenue cumule les fenêtres négatives et franchit rapidement `kick_thr` en 2 à 4 fenêtres.
- **Mécanique** (voir [`INTEGRATION.fr.md`](./INTEGRATION.fr.md)) :
  ```python
  step = -q_lg - drift
  step = max(step, decay_floor) if step < 0.0 else min(step, cap)
  sprt = max(0.0, sprt + step)
  ```
  L'**asymétrie** (`|decay_floor| < cap`) protège les joueurs légitimes tout en empêchant les tricheurs intermittents d'effacer leurs traces trop vite.

<p align="center">
  <img src="./assets/anim-sprt-vs-rules.gif" alt="Pic de lag vs triche discrète SPRT" width="760" />
</p>

---

## 4. Évolution des architectures (`PRC` → `PRISM` → `Spectra-3.x` → `Spectra-4`)

| Génération | Modèle représentatif | Entrée | Architecture clé | Verrou levé | FPR aveugle | F1 aveugle |
| --- | --- | :---: | --- | --- | ---: | ---: |
| **Gén. 1 : PRC** | `PRC-Open-0.5.5-1M` | `80×84` | Conformer dense (`0,98 M`) | Preuve de concept de la détection temporelle 80 ticks sans règles statiques | — | — |
| **Gén. 2 : PRISM** | `PRISM-Open-0.7.x` → `2.6-Plus1` | `80×84` → `80×98` | MoE épars → **Split-Head (RoPE+RelBias) SwiGLU MoE** (`5,0 M / A1,06 M`) | Grande capacité à faible coût CPU pour le jeu mixte tactile/CS/manette ; géométrie rétro-calculée 4 ticks (`98d`) | `4,16%` | `72,9%` |
| **Gén. 3 : Spectra-3.x** | `Spectra-Open-3.2.1` → `Spectra-3.5.1` | `80×98` → étendu | **Conseil hétérogène + mHC/Loop + WorldModel + Swarm Queen (320t/480t) + SPRT asymétrique** | Suppression des faux positifs sur lag mono-fenêtre ; rappel discret passé de `36,7%` à `80,0%` pour `0,28%` de FPR | `0,83%` → `0,28%` | `77,4%` → `86,5%` |
| **Gén. 4 : Spectra-4** | `Spectra-4` (Production) | Télémétrie physique & réseau haute dim. | **Conseil TriCore hétérogène** (cœurs bouclés profonds + cœur convolutif profond sans boucle) + **Swarm Queen consensus 480t** + SPRT calibré | Séparation fine entre gigue réseau / jeu mobile et aimbot discret, reach subtil et micro-velocity | **`0,28%`** | **`91,4%`** |

<p align="center">
  <img src="./assets/anim-evolution.gif" alt="Évolution sur quatre générations" width="760" />
</p>

---

## 5. Frontières pratiques : ce que l'IA doit (ou ne doit pas) gérer

Les modèles temporels ne remplacent pas les garde-fous déterministes évidents :
- **Domaine d'excellence de PRISM / Spectra** : intégrité PvP en temps réel — Reach subtil (`3,1–3,4 m`), Aimbot doux / Hitbox / KillAura, Anti-Knockback partiel (`Velocity`), Timer/Speed discret et variantes inédites en environnement multi-plateforme.
- **Domaine des vérifications déterministes légères** : invariants physiques sans ambiguïté — traversée de blocs (Phase/Noclip), paquets invalides, exploits créatif/spectateur, Fly/Scaffold prolongé hors combat.

Associer quelques invariants physiques simples à **Spectra** pour le combat offre la meilleure détection réelle avec une maintenance minimale et des faux positifs quasi nuls.
