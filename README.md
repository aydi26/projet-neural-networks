# Mini-projet Deep Learning – CIFAR-10

Classification d'images CIFAR-10 : trois CNN entraînés de zéro (baseline, régularisé, minimal)
et un modèle de transfer learning (MobileNetV2 gelé), comparés sur le même protocole.

Tout est dans **`projet.ipynb`**.

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook projet.ipynb
```

Puis *Kernel → Restart & Run All*. Le détail (temps de calcul, GPU, reprise en
plusieurs sessions, réglage de `FRACTION`) est expliqué dans la section
« Comment exécuter ce notebook » en tête du notebook.

Le notebook est versionné **sans sorties** : c'est l'exécution sur votre machine
qui les produit. Les résultats commentés dans la dernière section correspondent à
un entraînement CPU avec `FRACTION = 5` (environ 2 h).

## Ce qui est produit

Le dossier `results/` est créé automatiquement et contient :

| Fichier | Contenu |
|---|---|
| `<modèle>.keras` | meilleur checkpoint (plus faible `val_loss`) |
| `<modèle>_history.json` | loss et accuracy par epoch |
| `<modèle>_params.json` | learning rate, batch, patience, nb de paramètres, meilleure epoch |
| `curves_<modèle>.png` | courbes d'apprentissage |
| `ranking.csv`, `ranking.png` | classement sur le jeu de test |
| `confusion_matrix.png`, `good_examples.png`, `bad_examples.png` | analyse du meilleur modèle |

`results/` n'est pas dans le `.gitignore` : à vous de décider si vous committez
les artefacts (environ 10 Mo de modèles) pour le rendu.
