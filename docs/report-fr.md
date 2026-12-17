# my_torch

Projet Epitech **G-CNA-501**. Un réseau de neurones codé from scratch en C++, sans PyTorch, TensorFlow ni aucune librairie de machine learning. Il analyse des positions d'échecs au format **FEN** et prédit l'état de la partie :

| Label | Signification |
|---|---|
| `Nothing` | rien de particulier |
| `Check White` / `Check Black` | les blancs / les noirs mettent le roi adverse en échec |
| `Checkmate White` / `Checkmate Black` | les blancs / les noirs ont gagné (échec et mat) |
| `Stalemate` | pat (bonus, absent du dataset fourni) |

**Résultat : 96,1 % de bonnes prédictions** (macro-F1 0,948) sur 50 000 positions jamais vues, avec le réseau pré-entraîné [`my_torch_network.nn`](../my_torch_network.nn) :

```bash
make
./my_torch_analyzer --predict my_torch_network.nn chessboards.txt
```

## Sommaire

- [Compilation](#compilation)
- [Utilisation](#utilisation)
- [Fichier de configuration](#fichier-de-configuration)
- [Format du fichier `.nn`](#format-du-fichier-nn)
- [Architecture du code](#architecture-du-code)
- [Choix de conception](#choix-de-conception)
- [Benchmarks](#benchmarks)
- [Réseau final](#réseau-final)
- [Reproduire l'entraînement](#reproduire-lentraînement)

## Compilation

```bash
make        # compile my_torch_analyzer et my_torch_generator
make re     # recompile tout
make clean  # supprime les .o
make fclean # supprime les .o et les binaires
```

Il faut `g++` en **C++20**. Le code compile avec `-Wall -Wextra -Werror -O3 -fno-math-errno`. `-fno-math-errno` permet au compilateur de vectoriser la boucle d'Adam, qui appelle `sqrt` : elle passe de 9,6 ms à 2,7 ms par batch.

Pour entraîner plus vite sur sa propre machine : `make re ARCH=-march=native` (instructions AVX du processeur). Le `.nn` produit reste lisible partout.

La seule dépendance est **Eigen** (dans `lib/eigen/`, headers uniquement, licence MPL2). Elle sert **uniquement aux multiplications de matrices** dans `Tensor`. Tout le réseau est codé dans le projet : couches, activations, rétropropagation, loss, optimizers, entraînement, sauvegarde.

## Utilisation

### Générer des réseaux vierges

```bash
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2 ...]
```

Pour chaque fichier de config, `nb` réseaux sont créés dans le dossier courant, nommés `<config>_<i>.nn`. Exemple : `./my_torch_generator configs/basic_network.conf 3` crée `basic_network_1.nn`, `basic_network_2.nn` et `basic_network_3.nn`.

Chaque réseau reçoit son propre seed (`seed`, `seed + 1`, …, ou un seed aléatoire si la config n'en a pas). Ce seed est écrit dans le `.nn`, donc un réseau peut toujours être régénéré à l'identique.

### Entraîner et prédire

```bash
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
```

| Option | Description |
|---|---|
| `--train` | Entraîne le réseau de `LOADFILE` sur `CHESSFILE` (chaque ligne : FEN + label attendu) |
| `--predict` | Affiche une prédiction par position de `CHESSFILE`, dans l'ordre (label optionnel, ignoré) |
| `--save SAVEFILE` | En mode `--train`, sauvegarde dans `SAVEFILE` au lieu d'écraser `LOADFILE` |

```bash
./my_torch_generator configs/basic_network.conf 1
./my_torch_analyzer --train --save trained.nn basic_network_1.nn train.txt
./my_torch_analyzer --predict trained.nn boards.txt
```

En mode `--train`, chaque epoch est affichée :

```
training on 480000 positions (120000 from the file), validating on 30000
epoch 1/10 - lr 0.001000 - loss 0.8342 - val_loss 0.7548 - val_acc 0.6675 - 9.1s
...
network saved in 'trained.nn'
```

Toute erreur est affichée sur la sortie d'erreur et le programme quitte avec le code **84**. Les cas gérés : argument invalide, fichier absent, FEN invalide (avec son numéro de ligne), label inconnu, `.nn` corrompu, config invalide. En `--predict`, le fichier est entièrement validé avant d'afficher la première prédiction.

## Fichier de configuration

Format `clé = valeur`, `#` pour les commentaires. Seule `layers` est obligatoire. Une clé inconnue, en double ou hors limites est refusée avec un message explicite.

| Clé | Défaut | Valeurs | Rôle |
|---|---|---|---|
| `encoding` | `onehot` | `onehot`, `king_relative` | encodage des positions (voir [Choix de conception](#choix-de-conception)) |
| `layers` | **obligatoire** | `781, …, 6` ou `6181, …, 6` | tailles des couches. L'entrée fait la taille de l'encodage (781 ou 6181), la sortie 6 (un neurone par label) |
| `hidden_activation` | `relu` | `relu`, `leaky_relu`, `tanh`, `sigmoid` | activation des couches cachées (la sortie est toujours un softmax) |
| `weight_init` | `he` | `he`, `xavier`, `lecun` | initialisation des poids, loi normale centrée d'écart-type √(2/n_in), √(2/(n_in+n_out)) ou √(1/n_in) |
| `optimizer` | `sgd` | `sgd`, `momentum`, `adam` | algorithme de descente de gradient |
| `learning_rate` | `0.01` | > 0 | pas d'apprentissage initial |
| `lr_decay` | `1` | ]0, 1] | le learning rate est multiplié par ce facteur à chaque epoch |
| `momentum` | `0.9` | [0, 1) | inertie de l'optimizer `momentum` |
| `beta1`, `beta2` | `0.9`, `0.999` | [0, 1) | moyennes mobiles de l'optimizer `adam` |
| `epochs` | `20` | ≥ 1 | nombre maximal d'epochs |
| `batch_size` | `64` | ≥ 1 | taille des mini-batchs |
| `l2` | `0` | ≥ 0 | régularisation L2, ajoutée au gradient |
| `weight_decay` | `0` | ≥ 0 | weight decay découplé d'`adam` (AdamW) : chaque poids est réduit de `learning_rate × weight_decay × poids` à chaque pas |
| `dropout` | `0` | [0, 1) | proportion de neurones éteints après chaque couche cachée, à l'entraînement seulement |
| `augment` | `none` | `none` ou liste de `color_flip`, `mirror_files` | ajoute à l'entraînement les positions symétriques (couleurs inversées, colonnes en miroir) |
| `class_weights` | `none` | `none`, `balanced` | `balanced` pondère la loss par l'inverse de la fréquence de chaque classe |
| `validation_split` | `0.2` | [0, 1) | part des positions gardée pour la validation |
| `patience` | `5` | ≥ 0 | early stopping : arrêt après `patience` epochs sans amélioration de la val_loss (0 = désactivé) |
| `seed` | aléatoire | entier | seed de l'initialisation, du découpage train/validation et du mélange des batchs |

Exemple complet : [`configs/basic_network.conf`](../configs/basic_network.conf).

## Format du fichier `.nn`

```
MY_TORCH_NETWORK 1
encoding=king_relative
layers=6181,1024,128,6
hidden_activation=relu
optimizer=adam
learning_rate=0.001
...
seed=42
WEIGHTS
<binaire>
```

- **Un en-tête texte** : la version du format, puis la config complète, relue avec le même parser que les `.conf`. L'analyzer n'a que `LOADFILE` : c'est là qu'il retrouve l'architecture et tous les hyperparamètres d'entraînement.
- **Les poids en binaire** : pour chaque paramètre, `rows` et `cols` (uint64) puis `rows × cols` doubles. C'est exact au bit près et compact (1,9 Mo pour 781-256-128-6, 52 Mo pour le réseau final 6181-1024-128-6).

Un `.nn` sans clé `encoding` (créé avant son ajout) est lu en `onehot`. Au chargement, les formes des poids sont comparées aux couches de la config. Un fichier tronqué, incohérent ou suivi de données en trop est refusé.

## Architecture du code

```
includes/            src/
├── parsing/         ├── parsing/     arguments, FEN, dataset, labels, config
├── nn/              ├── nn/          le réseau de neurones (module générique)
└── analyzer/        ├── analyzer/    modes --train et --predict
                     └── generator/   my_torch_generator
lib/eigen/           multiplications de matrices
configs/             configurations de réseaux
benchmarks/          notebook de benchmarks, configs testées, logs, figures
```

**Le module `nn`** :

| Fichier | Rôle |
|---|---|
| `Tensor` | matrice row-major, une ligne par exemple du batch |
| `Layer`, `Dense`, `Activations`, `Dropout` | couches avec `forward` / `backward` / `params`. La première `Dense` ne multiplie que les entrées non nulles |
| `Init` | initialisations He, Xavier, LeCun |
| `SoftmaxCrossEntropy` | softmax + cross-entropy (pondérable par classe) |
| `SGD`, `Momentum`, `Adam`, `OptimizerFactory` | optimizers |
| `Network` | empile les couches à partir de la config, `forward`, `backward`, `predict`, `trainStep` |
| `Trainer`, `EarlyStopping` | boucle d'entraînement : epochs, mélange, validation, logs, lr decay, early stopping |
| `NetworkIO` | sauvegarde et chargement du `.nn` |

## Choix de conception

**Encodage `onehot` (781 valeurs).** Le FEN est transformé en un vecteur de 0 et de 1 :
- 768 pour les pièces : un one-hot par type de pièce (12) et par case (64) ;
- 1 pour le trait ;
- 4 pour les droits de roque ;
- 8 pour la colonne de prise en passant.

Le réseau voit donc directement « quelle pièce est sur quelle case », sans ordre artificiel entre les pièces.

**Encodage `king_relative` (6181 valeurs).** Les 781 valeurs de `onehot`, puis, pour chaque roi, la position de chaque autre pièce **par rapport à ce roi** : 2 rois × 12 types de pièce × 15 × 15 décalages (de −7 à +7 en rangée et en colonne). Un échec, c'est une pièce à un certain décalage du roi : un saut de cavalier, une diagonale, une ligne. En `onehot`, le réseau doit apprendre ce motif séparément pour chacune des 64 cases du roi. En `king_relative`, « tour à +3 sur la même colonne que le roi » est **un seul neurone d'entrée**, où que soit le roi. Aucune règle d'échecs n'est codée : on ne calcule ni les cases attaquées ni les coups légaux, on change seulement le repère des pièces.

**Symétries (`augment`).** Une position et son image par symétrie ont le même statut :
- `color_flip` : on retourne l'échiquier haut/bas et on échange les couleurs et le trait. `Check White` devient `Check Black`, et inversement ;
- `mirror_files` : on inverse les colonnes a↔h. Le label ne change pas, les droits de roque sont retirés (ils ne changent rien à un échec ou un mat).

Avec les deux, chaque position d'entraînement en donne 4. Seules les positions d'entraînement sont dupliquées, jamais celles de validation.

**Première couche creuse.** Une entrée `king_relative` contient au plus une centaine de 1 sur 6181 valeurs. La première `Dense` relève les valeurs non nulles du batch et ne multiplie que celles-là, en avant comme pour le gradient des poids. Elle ne calcule pas non plus le gradient de son entrée, qui ne sert à rien. Les calculs se font en `float`.

**Perceptron multicouche + softmax.** Il y a 6 neurones de sortie, un par label. Le softmax donne une probabilité par classe et la cross-entropy la pénalise. Avec les deux ensemble, le gradient de sortie se simplifie en `p − y`, ce qui est stable et simple. Les gradients de toutes les couches et activations sont vérifiés numériquement (gradient check, erreur d'environ 1e-10).

**Contre l'overfitting**, trois mécanismes se combinent :
- un **set de validation** jamais utilisé pour apprendre ;
- l'**early stopping**, qui s'arrête quand la val_loss ne progresse plus et **restaure les poids de la meilleure epoch** ;
- la régularisation par **dropout**, **L2** ou **weight decay** ;
- les **symétries**, qui multiplient par 4 les positions vues à l'entraînement.

Le découpage train/validation utilise le seed du réseau : relancer `--train` sur le même fichier garde la même validation, et le réseau ne s'entraîne jamais dessus.

**Mini-batch et encodage à la volée.** Les 2,4 millions de positions d'entraînement (symétries comprises) encodées en `king_relative` pèseraient environ 60 Go. Les positions sont donc gardées parsées, et chaque batch est encodé au moment où il est utilisé.

**Reproductibilité.** Un même `.conf` (avec `seed`) et un même dataset donnent **exactement le même réseau, au bit près**.

## Benchmarks

Le notebook [`benchmarks/benchmarks.ipynb`](../benchmarks/benchmarks.ipynb) (Jupyter + pandas + matplotlib) lance les vrais binaires, lit les logs de `--train` et trace les résultats. Les figures sont dans [`benchmarks/figures/`](../benchmarks/figures/) et le tableau complet dans [`benchmarks/results/summary.csv`](../benchmarks/results/summary.csv).

### Méthode

- **Données.** Les 723 019 lignes du dataset sont dédoublonnées et mélangées avec un seed fixe, puis découpées en trois fichiers **disjoints** :
  - **test** : 50 000 positions, jamais vues à l'entraînement, qui servent à comparer les runs ;
  - **benchmark** : 150 000 positions, dont 120 000 pour l'entraînement et 30 000 pour la validation ;
  - **entraînement final** : tout le reste.
- **Baseline** : 781-256-128-6, `relu`, init `he`, `adam` à 0.001, batch de 64, 10 epochs au maximum et `patience = 3`.
- **Recherche coordonnée.** On change **un seul hyperparamètre à la fois** par rapport à la baseline. Tous les runs ont le même seed (42), donc la même initialisation, le même découpage et le même ordre des batchs. Un second tour teste ensuite des **combinaisons** des meilleurs réglages. Un troisième tour (groupe `encodage`) mesure l'encodage `king_relative` et les symétries, seuls puis ensemble.
- **28 runs** au total, exécutés par 4 en parallèle.
- **Métriques** : accuracy et macro-F1 sur le test, rappel par classe, temps par epoch. L'early stopping restaure la meilleure epoch : les scores de test sont donc ceux de ces poids-là.

![Répartition des labels](../benchmarks/figures/dataset_distribution.png)

### Résultats

![Accuracy de chaque run](../benchmarks/figures/test_accuracy.png)

| # | Run | Groupe | Changement par rapport à la baseline | Test acc | Macro-F1 | Meilleure epoch | s/epoch |
|---|---|---|---|---|---|---|---|
| A | `king_relative_augment` | encodage | encoding=king_relative, layers=6181,256,128,6, augment=color_flip,mirror_files | 88.1 % | 0.854 | 2/5 | 28.8 |
| B | `final_recipe` | encodage | comme A avec layers=6181,1024,128,6, dropout=0.3, weight_decay=0.01, learning_rate=0.002, batch_size=256 | 87.4 % | 0.849 | 2/5 | 40.5 |
| C | `king_relative` | encodage | encoding=king_relative, layers=6181,256,128,6 | 84.6 % | 0.817 | 2/5 | 9.3 |
| D | `augment` | encodage | augment=color_flip,mirror_files | 81.4 % | 0.794 | 5/8 | 2.6 |
| 1 | `tanh` | activation | hidden_activation=tanh | 72.7 % | 0.705 | 6/9 | 10.0 |
| 2 | `tanh_dropout_0.2` | combinaison | hidden_activation=tanh, dropout=0.2, epochs=15 | 72.7 % | 0.709 | 15/15 | 10.6 |
| 3 | `dropout_0.4` | regularization | dropout=0.4 | 72.5 % | 0.710 | 8/10 | 10.1 |
| 4 | `adam_lr_0.003` | learning_rate | learning_rate=0.003 | 72.2 % | 0.703 | 3/6 | 9.6 |
| 5 | `781-128-6` | architecture | layers=781,128,6 | 72.2 % | 0.700 | 5/9 | 4.0 |
| 6 | `dropout_0.2` | regularization | dropout=0.2 | 71.9 % | 0.701 | 4/7 | 9.9 |
| 7 | `lecun` | init | weight_init=lecun | 71.5 % | 0.694 | 3/6 | 9.9 |
| 8 | `l2_1e-4` | regularization | l2=0.0001 | 71.2 % | 0.687 | 3/6 | 10.0 |
| 9 | `xavier` | init | weight_init=xavier | 71.1 % | 0.688 | 3/6 | 9.9 |
| 10 | `tanh_dropout_0.4_512-256` | combinaison | hidden_activation=tanh, dropout=0.4, layers=781,512,256,6, epochs=15 | 71.0 % | 0.690 | 13/15 | 22.8 |
| 11 | `leaky_relu` | activation | hidden_activation=leaky_relu | 70.9 % | 0.684 | 3/6 | 9.9 |
| 12 | `781-512-256-6` | architecture | layers=781,512,256,6 | 70.7 % | 0.687 | 2/5 | 22.0 |
| 13 | **`baseline`** | baseline | - | 70.7 % | 0.683 | 3/6 | 10.1 |
| 14 | `lr_decay_0.8` | lr_decay | lr_decay=0.8 | 70.6 % | 0.682 | 3/6 | 9.4 |
| 15 | `batch_32` | batch_size | batch_size=32 | 70.5 % | 0.686 | 2/5 | 12.0 |
| 16 | `batch_256` | batch_size | batch_size=256 | 70.4 % | 0.685 | 4/7 | 8.1 |
| 17 | `781-512-256-128-6` | architecture | layers=781,512,256,128,6 | 70.2 % | 0.683 | 2/5 | 22.7 |
| 18 | `adam_lr_0.0003` | learning_rate | learning_rate=0.0003 | 69.1 % | 0.671 | 5/8 | 9.9 |
| 19 | `tanh_dropout_0.4` | combinaison | hidden_activation=tanh, dropout=0.4, epochs=15 | 69.1 % | 0.674 | 15/15 | 10.8 |
| 20 | `momentum` | optimizer | optimizer=momentum, learning_rate=0.01 | 68.9 % | 0.670 | 6/9 | 8.3 |
| 21 | `tanh_dropout_0.4_decay` | combinaison | hidden_activation=tanh, dropout=0.4, lr_decay=0.9, epochs=15 | 68.7 % | 0.668 | 15/15 | 10.7 |
| 22 | `sgd` | optimizer | optimizer=sgd, learning_rate=0.05 | 68.6 % | 0.661 | 10/10 | 8.5 |
| 23 | `sigmoid` | activation | hidden_activation=sigmoid | 68.3 % | 0.668 | 10/10 | 10.4 |
| 24 | `balanced` | class_weights | class_weights=balanced | 66.1 % | 0.661 | 2/5 | 9.3 |

Les runs A à D (troisième tour) utilisent la version actuelle du code (`float`, première couche creuse) et tournaient en même temps que deux entraînements complets : leurs temps par epoch ne se comparent pas à ceux des runs 1 à 24, faits avec la première version (`double`).

### Ce qu'on en retient

**1. L'overfitting est la limite principale.** La baseline atteint sa meilleure val_loss dès l'epoch 3, puis la val_loss remonte pendant que la loss d'entraînement continue de baisser : le réseau apprend les positions par cœur. Ce qui marche le mieux est donc ce qui limite l'overfitting :
- le dropout et l'activation tanh ;
- un réseau plus **petit** : 781-128-6 obtient 72,2 % pour 2,5× moins de calcul.

Les réseaux plus gros (512-256, 512-256-128) ne gagnent rien et coûtent 2,2× plus cher par epoch. L'early stopping est indispensable : sans lui, la baseline finirait à une val_loss de 0,88 au lieu de 0,66.

![Overfitting](../benchmarks/figures/overfitting.png)

**2. Adam est nettement meilleur que SGD et momentum** à budget d'epochs égal : 70,7 % contre 68,9 % et 68,6 %, et il y arrive en 3 epochs au lieu de 10. Avec Adam :
- un learning rate de 0.0003 est trop lent (69,1 %) ;
- un learning rate de 0.003 converge plus vite (72,2 %), mais overfitte dès l'epoch 3.

![Optimizers](../benchmarks/figures/curves_optimizer.png)

**3. Les activations.**
- **tanh** est la meilleure (72,7 %).
- **leaky_relu** fait comme relu.
- **sigmoid** est la moins bonne (68,3 %) : elle sature, ses gradients deviennent très petits et elle apprend lentement. Elle progresse encore à la 10e epoch.

![Activations](../benchmarks/figures/curves_activation.png)

**4. Les initialisations** LeCun (71,5 %) et Xavier (71,1 %) font un peu mieux que He (70,7 %). L'écart est faible, de l'ordre de la variation entre deux seeds.

**5. Les autres réglages** jouent peu dans ce budget :
- la **taille de batch** : 32 est plus lent par epoch, 256 fait moins de mises à jour, et 64 est un bon compromis ;
- le **lr decay** ne change rien sur 10 epochs, l'early stopping arrêtant l'entraînement avant que le learning rate ne baisse beaucoup.

**6. `class_weights=balanced` échange de l'accuracy contre de l'équilibre.** L'accuracy globale baisse (66,1 %), mais le rappel des classes rares monte :
- `Checkmate Black` passe de 71 % à 81 % ;
- `Check Black` passe de 51 % à 66 % ;
- au prix de `Nothing`, qui descend de 82 % à 58 %.

Comme l'évaluation se fait sur des positions du même type que le dataset, on garde `none`. L'option reste utile si on veut détecter les mats en priorité.

![Coût et poids par classe](../benchmarks/figures/cost_and_class_weights.png)

**7. Les combinaisons ne s'additionnent pas toujours.**
- **tanh + dropout 0.2** égale le meilleur score, et sa val_loss baisse **encore** à la 15e epoch.
- **tanh + dropout 0.4** est trop régularisé et sous-apprend (69,1 %).

Au deuxième tour, c'est tanh + dropout 0.2 qui était le meilleur, et le premier réseau final (82,8 % sur le test) l'utilisait.

**8. L'encodage et les symétries comptent bien plus que tous les hyperparamètres.** Les deux premiers tours ne gagnent que 2 points sur la baseline. Le troisième en gagne 17 :
- les **symétries** seules : **81,4 %** (+10,7 points). Le réseau voit 4× plus de positions, et sa val_loss remonte bien plus tard ;
- **`king_relative`** seul : **84,6 %** (+14 points). L'overfitting reste fort (val_loss au plus bas dès l'epoch 2), parce qu'il y a beaucoup plus de poids pour toujours 120 000 positions ;
- les **deux ensemble** : **88,1 %** (+17,4 points). Chacun corrige ce que l'autre ne fait pas : l'encodage rend un échec facile à voir, les symétries donnent assez de positions pour que la grande première couche n'apprenne pas par cœur.

La recette du réseau final (B) ne fait pas mieux que A sur 120 000 positions : son réseau 1024-128 et sa régularisation sont faits pour les 2,4 millions de positions de l'entraînement final.

![Encodage et symétries](../benchmarks/figures/curves_encodage.png)

Limite de la méthode : un seul seed par run. Des écarts de moins d'environ 0,5 point ne sont pas significatifs. Toutes les courbes d'apprentissage, par groupe, sont dans [`benchmarks/figures/`](../benchmarks/figures/).

## Réseau final

Le réseau [`my_torch_network.nn`](../my_torch_network.nn) est créé à partir de [`configs/final_network.conf`](../configs/final_network.conf) :

| Réglage | Valeur | Pourquoi |
|---|---|---|
| `encoding` | `king_relative` | +14 points sur la baseline (tour 3) |
| `augment` | `color_flip,mirror_files` | +10,7 points seul, +17,4 avec `king_relative` (tour 3) |
| `layers` | 6181-1024-128-6 | avec 2,4 millions de positions par epoch, un réseau plus large a de quoi apprendre |
| `hidden_activation` | `relu` | l'activation de la baseline. tanh gagnait 2 points avec l'ancien encodage, mais n'a pas été retesté avec `king_relative` |
| `dropout` | 0.3 | limite l'apprentissage par cœur de la grande première couche |
| `optimizer` | `adam`, `weight_decay = 0.01` | Adam est le meilleur optimizer (tour 1). Le weight decay découplé (AdamW) freine la croissance des poids |
| `learning_rate` | 0.002, `lr_decay = 1` | voir plus bas |
| `batch_size` | 256 | 4× moins de mises à jour qu'avec 64, compensées par un learning rate 2× plus grand |
| `epochs`, `patience` | 30, 3 | l'early stopping choisit l'epoch |

Il est entraîné sur les 672 919 positions hors test : 605 718 pour l'entraînement, soit **2 422 872 avec les symétries**, et 67 301 pour la validation, sans symétries. La meilleure val_loss est à l'epoch 15, l'early stopping arrête l'entraînement à l'epoch 18 et restaure les poids de l'epoch 15. Ça prend 36 minutes sur un seul thread, environ 2 minutes par epoch (avec un autre entraînement en parallèle).

| Mesure sur le test (50 000 positions) | Valeur |
|---|---|
| **Accuracy** | **96,1 %** (82,8 % pour le premier réseau final) |
| Macro-F1 | 0,948 |
| Accuracy en validation (epoch 15) | 96,1 % |

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| Nothing | 0,997 | 0,992 | 0,994 |
| Check White | 0,951 | 0,934 | 0,942 |
| Check Black | 0,947 | 0,948 | 0,947 |
| Checkmate White | 0,912 | 0,940 | 0,926 |
| Checkmate Black | 0,927 | 0,937 | 0,932 |

![Réseau final](../benchmarks/figures/final_network.png)

**Ce qu'on observe :**
- **Pas d'overfitting.** La val_loss baisse jusqu'à l'epoch 15, puis stagne. L'accuracy en validation (96,1 %) est la même que sur le test, que le réseau n'a jamais vu.
- **`lr_decay` reste à 1.** Le même réseau avec `lr_decay = 0.9` ([log](../benchmarks/results/final_network_lr_decay_0.9.log)) atteint sa meilleure val_loss dès l'epoch 6 et ne fait que **95,2 %** sur le test. Le weight decay est multiplié par le learning rate : quand le learning rate baisse, la régularisation baisse aussi, et le réseau apprend par cœur plus vite (loss d'entraînement de 0,047 contre 0,089 à l'epoch 9).
- **Les erreurs restantes sont entre échec et mat du même camp.** Sur les 1 932 erreurs, 1 700 (88 %) prennent un échec pour un mat ou l'inverse : 6 % des `Check White` sont prédits `Checkmate White`, 6 % des `Checkmate Black` sont prédits `Check Black`. Il n'y a **aucune confusion entre les camps**. Distinguer un échec d'un mat demande de savoir si le roi peut s'échapper, bloquer ou prendre la pièce qui attaque, ce qui dépend de toute la position.
- **`Stalemate` n'est jamais prédit**, ce qui est attendu : le dataset n'en contient aucun.

## Reproduire l'entraînement

```bash
make ARCH=-march=native
python -m venv .venv && .venv/bin/pip install -r benchmarks/requirements.txt
# dézipper le dataset dans dataset/
.venv/bin/jupyter nbconvert --to notebook --execute --inplace benchmarks/benchmarks.ipynb
```

Le notebook recrée les fichiers de données (`benchmarks/data/`, à partir de `dataset/` avec un seed fixe), relance les runs qui n'ont pas de log dans `benchmarks/results/`, puis entraîne `my_torch_network.nn` avec [`configs/final_network.conf`](../configs/final_network.conf). Sans le notebook :

```bash
./my_torch_generator configs/final_network.conf 1
./my_torch_analyzer --train --save my_torch_network.nn final_network_1.nn benchmarks/data/full_train.txt
```

## Auteurs

- Manmohit Singh Lal
- Alexandre Rousselle
