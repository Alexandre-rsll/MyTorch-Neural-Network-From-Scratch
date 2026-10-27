# my_torch

Projet Epitech **G-CNA-501**. Il s'agit d'implémenter un réseau de neurones
from scratch, sans PyTorch, TensorFlow ou autre librairie de ML, pour analyser
des positions d'échecs au format **FEN**.

Le réseau prédit l'état d'une partie :

- `Nothing` : rien de particulier
- `Check White` / `Check Black` : échec
- `Checkmate White` / `Checkmate Black` : échec et mat
- `Stalemate` : pat

## Binaires

| Binaire               | Rôle                                                        |
|-----------------------|-------------------------------------------------------------|
| `my_torch_generator`  | Génère des réseaux de neurones vierges à partir de fichiers de config |
| `my_torch_analyzer`   | Entraîne un réseau ou l'utilise pour faire des prédictions  |

## Installation

```bash
git clone <url-du-repo> my_torch
cd my_torch
make
```

## Utilisation

### Générer un réseau

```bash
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2 ...]
```

- `config_file_i` : fichier de configuration décrivant l'architecture du réseau
- `nb_i` : nombre de réseaux à générer avec cette configuration

### Entraîner / prédire

```bash
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE FILE
```

| Option            | Description                                                   |
|-------------------|---------------------------------------------------------------|
| `--train`         | Entraîne le réseau chargé depuis `LOADFILE` sur les données de `FILE` |
| `--predict`       | Affiche une prédiction pour chaque position FEN de `FILE`     |
| `--save SAVEFILE` | Sauvegarde le réseau entraîné dans `SAVEFILE` (sinon `LOADFILE` est écrasé) |
| `LOADFILE`        | Fichier contenant un réseau de neurones                       |
| `FILE`            | Fichier de positions FEN (avec le résultat attendu en mode `--train`) |

### Exemple

```bash
./my_torch_generator basic_network.conf 1
./my_torch_analyzer --train --save my_torch_network.nn my_torch_network_1.nn datasets/train.txt
./my_torch_analyzer --predict my_torch_network.nn datasets/test.txt
```

## Structure du projet

```
.
├── Makefile
├── README.md
├── src/          # Code source (réseau, couches, fonctions d'activation, parsing FEN)
├── configs/      # Fichiers de configuration des réseaux
├── datasets/     # Jeux de données d'entraînement et de test
└── tests/        # Tests unitaires
```

## Auteurs

- Manmohit Singh Lal
