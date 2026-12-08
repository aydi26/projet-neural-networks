# Présentation orale – Classification d'images CIFAR-10

**Intervenants :** Clément, Richard, Adrian
**Durée :** 10 minutes de présentation, puis les questions
**Support de démonstration :** le notebook déjà exécuté (`projet.html` ou `projet.ipynb`) et les figures du dossier `results/`

> **À noter :** la répartition de la parole suit l'ordre logique du projet. Elle ne dit pas qui a codé quoi : nous n'avons pas de trace fiable de ça. Si quelqu'un a surtout travaillé sur une partie, échangez les rôles pour que chacun présente ce qu'il connaît le mieux. Chacun doit quand même pouvoir répondre à des questions sur l'ensemble du projet.

Tous les chiffres de ce document viennent de l'exécution du notebook commitée dans le dépôt (`results/ranking.csv`, `results/*_params.json`, `results/*_history.json`).

---

## A. Déroulement général

| Ordre | Qui | Partie | Durée | Objectif |
|---|---|---|---|---|
| 1 | **Clément** | Introduction, problème, données, méthode commune | ~3 min | Faire comprendre la question qu'on se pose et comment on a organisé l'expérience pour comparer les modèles à armes égales |
| 2 | **Richard** | Les trois CNN entraînés de zéro (simple, régularisé, minimal) | ~3 min 15 | Expliquer ce qu'est un CNN, ce qu'est le surapprentissage, et ce que chaque modèle nous a appris |
| 3 | **Adrian** | Transfer learning, classement final, analyse des erreurs, difficultés et limites | ~3 min 15 | Montrer le modèle gagnant, pourquoi il gagne, où il se trompe, et rester honnête sur les limites |
| 4 | **Clément** | Conclusion | ~30 s | Répondre à la question de départ et ouvrir sur la suite |

**Le fil conducteur, que les trois doivent avoir en tête :**
> « Avec peu d'images, vaut-il mieux entraîner un réseau de zéro, ou réutiliser un réseau qui a déjà appris à voir ? »

Réponse : réutiliser. **83,2 %** pour le transfer learning, contre **56,8 %** au mieux pour un réseau entraîné de zéro.

**Démonstration :** pas de démo à part. Chaque intervenant montre ses figures pendant qu'il parle. Avant l'oral, ouvrez `projet.html` et les images de `results/` dans des onglets, dans l'ordre :
1. `examples.png`
2. `curves_1_simple_cnn.png`
3. `curves_2_reg_cnn.png`
4. `curves_4_tiny_cnn.png`
5. `curves_3_mobilenet_frozen.png`
6. `ranking.png`
7. `confusion_matrix.png`
8. `bad_examples.png`

---

## B. Script oral complet

> Le texte est écrit pour être dit, pas lu. Les passages entre crochets sont des indications de mise en scène : on ne les prononce pas. Repérez les idées clés en **gras** ; si vous oubliez une phrase, ce n'est pas grave tant que l'idée passe.

### Intervenant 1 – Clément (~3 min)

*[Écran : titre du notebook, puis `examples.png`]*

Bonjour à tous. Avec Richard et Adrian, on va vous présenter notre projet de deep learning : apprendre à un ordinateur à **reconnaître ce qu'il y a sur une photo**.

On a travaillé sur un jeu de données très connu, qui s'appelle **CIFAR-10**. Ce sont de toutes petites images en couleur, 32 pixels sur 32, réparties en dix catégories : avion, voiture, oiseau, chat, cerf, chien, grenouille, cheval, bateau et camion.

*[Montrer la grille d'exemples]*

Comme vous voyez, c'est minuscule. Même pour nous, certaines images sont difficiles à reconnaître. Et c'est justement ce qui rend le problème intéressant.

Le jeu complet contient 60 000 images. Nous, on a volontairement **gardé seulement un cinquième** des données. Pourquoi ? Pour deux raisons. D'abord, pour que l'entraînement tienne sur nos ordinateurs portables, sans carte graphique. Ensuite, et surtout, parce que dans la vraie vie on a rarement des millions d'images étiquetées. Donc on s'est posé une question simple :

**quand on a peu d'images, quelle est la meilleure stratégie ?** Construire un réseau de neurones et l'entraîner de zéro ? Ou partir d'un réseau qui a déjà appris à reconnaître des objets sur d'autres images ?

Pour y répondre, on a préparé les données avec soin. On a pris **10 000 images pour l'entraînement**, et **2 000 pour le test final**, en gardant exactement le même nombre d'images par catégorie. Comme ça, aucune classe n'est favorisée.

Sur les 10 000 images d'entraînement, on en met 2 000 de côté pour la **validation**. C'est important de bien distinguer les deux :
- la validation, c'est ce qu'on regarde **pendant** l'entraînement pour savoir si le modèle progresse vraiment ;
- le test, on n'y touche **qu'à la toute fin**, une seule fois, pour noter les modèles. C'est un peu comme un examen dont on ne connaît pas les sujets à l'avance.

On a aussi ramené les pixels entre 0 et 1, au lieu de 0 à 255. Ça aide le réseau à apprendre de façon plus stable.

Enfin, pour que la comparaison soit juste, **tous les modèles suivent exactement le même protocole**. Même optimiseur, Adam ; même taille de paquets d'images ; et surtout la même règle d'arrêt. On lance l'entraînement avec un nombre d'époques énorme, 10 000, mais un mécanisme appelé **early stopping** l'arrête tout seul. Une époque, c'est un passage complet sur toutes les images d'entraînement. Le principe de l'early stopping : si l'erreur sur la validation ne s'améliore plus pendant 8 époques d'affilée, on s'arrête, et on garde **la meilleure version** du modèle. Chaque fois, on sauvegarde le modèle, l'historique de ses scores et ses réglages.

**[Transition]** Avec ce cadre en place, on a d'abord essayé la voie « classique » : construire nos propres réseaux et les entraîner de zéro. Richard va vous montrer ce que ça a donné.

---

### Intervenant 2 – Richard (~3 min 15)

*[Écran : schéma du modèle 1 dans le notebook, puis les courbes]*

Merci Clément. Pour reconnaître des images, on utilise un type de réseau particulier : un **réseau de neurones convolutif**, ou **CNN**.

L'idée est assez intuitive. Au lieu de regarder toute l'image d'un coup, le réseau fait glisser de **petits filtres**, des carrés de 3 pixels sur 3, sur toute l'image. Les premiers filtres repèrent des choses simples, comme des bords ou des taches de couleur. Les couches suivantes combinent ces éléments pour reconnaître des formes plus complexes : une roue, une oreille, une aile. Entre deux couches, on réduit la taille de l'image, ce qu'on appelle le **pooling**, pour ne garder que l'information utile.

On a testé trois CNN entraînés de zéro.

**Le premier, c'est notre modèle de référence.** Deux couches de convolution, puis une grosse couche classique pour décider de la catégorie. Il a environ **316 000 paramètres**, c'est-à-dire 316 000 nombres que le réseau ajuste pendant l'entraînement. Il fait **55,7 %** de bonnes réponses sur le test.

*[Montrer `curves_1_simple_cnn.png`]*

Mais regardez ses courbes. Sur les images d'entraînement, il monte jusqu'à 84 % de réussite. Sur la validation, il plafonne autour de 56 à 60 %, et l'erreur de validation se met même à remonter après l'époque 9. C'est le signe typique du **surapprentissage** : le modèle **apprend par cœur** les images qu'il a vues, au lieu d'apprendre ce qui fait qu'un chat est un chat. C'est comme un élève qui apprend les corrigés par cœur et qui est perdu dès que l'exercice change.

**Le deuxième modèle essaie de corriger ça.** On a ajouté plusieurs techniques de **régularisation**, c'est-à-dire des moyens d'empêcher le réseau d'apprendre par cœur :
- la **data augmentation** : on montre au réseau des images légèrement modifiées, retournées, tournées ou zoomées, ce qui revient à lui donner plus d'exemples ;
- le **dropout** : on éteint des neurones au hasard pendant l'entraînement, pour qu'il ne dépende pas de quelques-uns ;
- une **pénalité sur les poids**, pour garder un modèle simple ;
- et la **batch normalization**, qui stabilise l'apprentissage.

*[Montrer `curves_2_reg_cnn.png`]*

Résultat : le surapprentissage a bien disparu. Entraînement et validation sont au même niveau, autour de 55 %. Mais sur le test, il ne fait que **52,7 %**, moins bien que le premier. Pourquoi ? Sur les courbes, on voit que l'erreur de validation **saute d'une époque à l'autre**. Ces variations ont déclenché l'arrêt automatique trop tôt, alors que le modèle était encore en train d'apprendre. Avec un peu plus de patience ou un pas d'apprentissage plus petit, il aurait sûrement fait mieux. C'est une vraie leçon pour nous : **régulariser, ça se règle**, ce n'est pas magique.

**Le troisième, c'est un CNN minuscule** : à peine **5 400 paramètres**, soixante fois moins que le premier. On voulait savoir jusqu'où un tout petit modèle peut aller.

*[Montrer `curves_4_tiny_cnn.png`]*

Il apprend très lentement : plus de 600 époques avant de s'arrêter. Mais il atteint **56,8 %**, autant que le premier modèle, et sans surapprentissage. Ça montre que les centaines de milliers de paramètres du premier modèle servaient surtout… à mémoriser.

**[Transition]** Bref, en partant de zéro avec seulement 8 000 images, on plafonne autour de 55 %. Le problème, c'est qu'on demande au réseau de tout apprendre seul, y compris à voir. Adrian va vous montrer comment on a contourné ça.

---

### Intervenant 3 – Adrian (~3 min 15)

*[Écran : cellule du modèle 3, puis `curves_3_mobilenet_frozen.png`]*

Merci Richard. Notre idée, c'est le **transfer learning**, l'apprentissage par transfert. Plutôt que de tout réapprendre, on part d'un réseau qui a **déjà appris à voir**.

On a pris **MobileNetV2**, un réseau entraîné par Google sur **ImageNet** : plus d'un million de photos, dans mille catégories. Il sait déjà reconnaître des bords, des textures, des formes, et même des animaux et des véhicules. On a **gelé** ce réseau, c'est-à-dire qu'on ne modifie pas ce qu'il sait. On a juste ajouté par-dessus une petite couche de décision, qui apprend à traduire ce qu'il voit en nos dix catégories. On n'entraîne donc que **12 800 paramètres** sur plus de deux millions.

Petit détail technique : MobileNetV2 est fait pour des images plus grandes. On agrandit donc nos images de 32 à 96 pixels, et on met les valeurs des pixels dans le format qu'il attend.

*[Montrer les courbes]*

Les courbes sont beaucoup plus propres. Et on remarque un truc qui peut surprendre : la validation est **au-dessus** de l'entraînement. Ce n'est pas une erreur. Pendant l'entraînement, le modèle voit des images déformées et a des neurones éteints. Ça rend l'exercice plus dur. En validation, il voit les vraies images.

*[Montrer `ranking.png`]*

Voici le classement final sur le test :
- MobileNetV2 gelé : **83,2 %** ;
- le CNN minimal : 56,8 % ;
- le CNN simple : 55,7 % ;
- et le CNN régularisé : 52,7 %.

Le transfer learning gagne de **plus de 26 points**. Pour comparer, le hasard ferait 10 %.

*[Montrer `confusion_matrix.png`]*

On a ensuite regardé **où il se trompe**, avec la matrice de confusion. En ligne, la vraie catégorie ; en colonne, ce que le modèle a prédit. La diagonale, ce sont les bonnes réponses. Il est excellent sur les **voitures, camions et bateaux** : des formes rigides, souvent sur une route ou sur l'eau. Il a plus de mal avec les **chats et les chiens** : 29 chiens pris pour des chats, 19 chats pris pour des chiens. Ensuite viennent les cerfs pris pour des chevaux.

*[Montrer `bad_examples.png`]*

Honnêtement, ces erreurs sont assez logiques. Sur une image de 32 pixels agrandie, les détails qui distinguent un chat d'un chien, comme le museau ou les oreilles, disparaissent.

Côté **difficultés**, on en retient trois :
- **la puissance de calcul.** TensorFlow n'utilise plus la carte graphique sous Windows. On a donc tout fait sur processeur, et c'est aussi pour ça qu'on a réduit le jeu de données ;
- **la fiabilité du notebook.** Relancer certaines cellules dans le désordre redivisait les pixels par 255 ou redécoupait les données. On a réécrit ces cellules pour qu'on puisse les relancer sans risque ;
- **le réglage du modèle régularisé**, dont Richard vous a parlé.

Et il faut être honnête sur les **limites**. Notre test ne contient que 2 000 images. L'écart d'un point entre le CNN simple et le CNN minimal **n'est donc pas significatif**. D'ailleurs, lors d'une exécution précédente, leur ordre était inversé. On n'a fait qu'un seul entraînement par modèle, sur un cinquième des données. Par contre, l'avance du transfer learning, elle, est nette.

**[Transition]** Clément va conclure.

---

### Intervenant 4 – Clément, conclusion (~30 s)

Pour revenir à notre question de départ : **quand on a peu d'images, réutiliser un réseau déjà entraîné est clairement la meilleure stratégie**. Entraîner de zéro, on se heurte soit au par cœur, soit à un apprentissage difficile à régler.

Si on avait plus de temps, on testerait trois choses :
- mieux régler le modèle régularisé ;
- utiliser tout le jeu de données ;
- surtout, faire du **fine-tuning**, c'est-à-dire débloquer les dernières couches de MobileNetV2 pour les adapter à nos images.

Merci de votre attention, on est prêts pour vos questions.

---

## C. Transitions (récapitulatif)

| De → à | Phrase |
|---|---|
| Clément → Richard | « Avec ce cadre en place, on a d'abord essayé la voie classique : construire nos propres réseaux et les entraîner de zéro. Richard va vous montrer ce que ça a donné. » |
| Richard → Adrian | « En partant de zéro avec seulement 8 000 images, on plafonne autour de 55 %. Le problème, c'est qu'on demande au réseau de tout apprendre seul, y compris à voir. Adrian va vous montrer comment on a contourné ça. » |
| Adrian → Clément | « Clément va conclure. » |

**Conseils :**
- Celui qui reprend la parole commence par « Merci [prénom] », puis enchaîne directement sur le contenu, sans se représenter.
- Seul Clément dit « bonjour » et « merci de votre attention ».

---

## D. Questions-réponses probables

> **Règle d'or :** si vous ne savez pas, dites-le, puis expliquez comment vous le vérifieriez. C'est bien mieux perçu qu'une réponse inventée.

### Sur les données et le protocole

**1. Pourquoi seulement un cinquième du dataset ?**
> D'abord pour le temps de calcul : on était sur processeur. Ensuite parce que ça rend la question plus intéressante : avec peu de données, on voit vraiment la différence entre entraîner de zéro et réutiliser un réseau. Dans le notebook, il suffit de mettre `FRACTION = 1` pour tout utiliser.

*Vigilance :* précisez que le tirage garde **le même nombre d'images par classe** (1 000 par classe avant de mettre de côté la validation, 200 par classe en test). On fixe aussi une **graine aléatoire** (42), pour que le tirage soit toujours le même.

**2. Quelle différence entre validation et test ?**
> La validation sert pendant l'entraînement : c'est elle qui décide quand arrêter et quelle version garder. Donc indirectement, le modèle s'est « adapté » à elle. Le test n'est jamais utilisé avant la fin. C'est le seul score vraiment honnête.

**3. Pourquoi `epochs=10000` ? Ça n'a pas pris des jours ?**
> Non, c'est une borne haute. C'est l'early stopping qui arrête : dès que l'erreur de validation ne s'améliore plus pendant 8 époques, on s'arrête et on restaure les meilleurs poids. En pratique, ça s'est arrêté entre 17 et 22 époques, sauf pour le tout petit modèle, à 632. L'exécution complète prend environ 15 minutes sur un portable.

**4. Quelle fonction de perte ? Pourquoi softmax ?**
> La dernière couche est un **softmax** : elle transforme les dix sorties en probabilités qui font 100 % au total. La perte est l'**entropie croisée**. Elle est petite quand le modèle donne une forte probabilité à la bonne classe, et grande quand il est sûr de lui et se trompe. On utilise la version « sparse », parce que nos étiquettes sont des numéros de classe (0 à 9), pas des vecteurs.

**5. C'est quoi Adam ?**
> C'est l'algorithme qui ajuste les poids. À chaque paquet d'images, on calcule dans quelle direction modifier chaque poids pour réduire l'erreur : c'est la **rétropropagation**. Adam fait ce pas en adaptant automatiquement sa taille pour chaque poids. On a pris un pas d'apprentissage de 0,001, la valeur standard.

### Sur les modèles

**6. Pourquoi des CNN plutôt qu'un réseau classique ?**
> Un réseau classique relierait chaque pixel à chaque neurone : énormément de paramètres, et aucune notion de voisinage. Le CNN réutilise **les mêmes petits filtres partout sur l'image**. Il a donc beaucoup moins de paramètres, et il reconnaît un motif où qu'il soit dans l'image.

**7. Comment calcule-t-on le nombre de paramètres d'une convolution ?**
> Pour la première couche du modèle 1 : 32 filtres de 3×3 sur 3 canaux de couleur, plus un biais par filtre. Ça fait 3×3×3×32 + 32 = **896**.

*Vigilance :* dans le modèle 1, l'essentiel des paramètres (295 040 sur 315 722) est dans la couche dense après le `Flatten`. C'est justement ce qui favorise le par cœur.

**8. C'est quoi le Global Average Pooling ?**
> Au lieu d'aplatir toute la carte de caractéristiques en un long vecteur, on fait la moyenne de chaque carte. On obtient un nombre par filtre. Ça supprime la grosse couche dense, donc beaucoup de paramètres, et ça limite le surapprentissage.

**9. Pourquoi le modèle régularisé fait-il moins bien que le simple ?**
> Il ne surapprend plus : entraînement et validation sont au même niveau, autour de 55 %. Mais il était encore en train d'apprendre quand il s'est arrêté. Sa perte de validation variait beaucoup d'une époque à l'autre, entre 1,40 et 2,01. Ça a déclenché l'early stopping trop tôt, à l'époque 22, en gardant l'époque 14. Notre hypothèse, qu'on n'a pas testée : la combinaison batch normalization + data augmentation sur un petit jeu de données rend la validation instable. On augmenterait la patience ou on baisserait le pas d'apprentissage.

*Vigilance :* ne dites pas « la régularisation ne marche pas ». Elle a fait **ce qu'on attendait** : supprimer le surapprentissage. C'est le **réglage** qui manque.

**10. Comment un modèle de 5 400 paramètres égale-t-il un modèle de 316 000 ?**
> Le gros modèle utilise sa capacité en plus pour mémoriser les images d'entraînement, pas pour mieux généraliser. Le petit n'a pas assez de place pour apprendre par cœur. Il apprend donc lentement des règles plus générales. Et l'écart entre les deux, environ un point, n'est pas significatif.

**11. Pourquoi MobileNetV2 et pas ResNet ou VGG ?**
> MobileNetV2 est conçu pour être léger. Il utilise des convolutions séparables qui coûtent beaucoup moins de calculs. Comme on tournait sur processeur, c'était le bon compromis. Un ResNet aurait sans doute donné un peu mieux, mais beaucoup plus lentement.

**12. Pourquoi geler le réseau ? Pourquoi ne pas tout réentraîner ?**
> Avec 8 000 images, réentraîner 2,2 millions de paramètres risquerait de détruire ce que le réseau sait déjà, et de surapprendre. En le gelant, on n'apprend que 12 810 paramètres, ce qui est raisonnable. L'étape suivante serait le **fine-tuning** : dégeler les dernières couches avec un pas d'apprentissage très petit.

**13. Pourquoi agrandir les images à 96×96 ?**
> MobileNetV2 réduit beaucoup la taille de l'image au fil des couches. Avec du 32×32, la carte finale ferait 1 pixel sur 1, et il ne resterait presque rien d'exploitable. À 96×96, on obtient une carte de 3×3. Agrandir n'ajoute pas de détails, mais ça permet au réseau de fonctionner dans les conditions proches de son entraînement.

**14. Pourquoi la validation est-elle au-dessus de l'entraînement pour MobileNetV2 ?**
> Parce que la data augmentation et le dropout ne sont actifs **que pendant l'entraînement**. Le modèle s'entraîne sur des images déformées avec des neurones éteints, mais il est évalué sur les vraies images, avec tout le réseau. Ce n'est pas anormal.

### Sur les résultats et les limites

**15. 83 %, c'est bien ?**
> Pour notre cadre, oui : un cinquième des données, réseau gelé, sur processeur. Les meilleurs modèles publiés dépassent largement 95 % sur CIFAR-10. Mais ils utilisent tout le dataset, de grands réseaux, du fine-tuning complet et beaucoup de calcul. Ce n'était pas notre objectif : on voulait **comparer des stratégies** dans les mêmes conditions.

**16. Quelle différence entre accuracy et F1 macro ?**
> L'accuracy, c'est le pourcentage de bonnes réponses. Le F1 combine deux choses pour chaque classe : la **précision** (quand le modèle dit « chat », a-t-il raison ?) et le **rappel** (parmi les vrais chats, combien en a-t-il trouvé ?). « Macro » veut dire qu'on fait la moyenne sur les dix classes, à poids égal. Comme nos classes sont équilibrées, les deux mesures sont proches : 83,2 % et 0,830.

**17. Vos résultats sont-ils reproductibles ?**
> On fixe la graine aléatoire, mais les calculs sur processeur ne sont pas parfaitement déterministes, et la version de Python ou de TensorFlow joue aussi. D'ailleurs, une exécution précédente donnait 57,0 % pour le CNN simple et 56,1 % pour le minimal, soit l'ordre inverse. Pour conclure solidement, il faudrait entraîner chaque modèle plusieurs fois et regarder la moyenne. Par contre, l'écart de 26 points pour le transfer learning ne fait aucun doute.

*Vigilance :* sur 2 000 images de test, l'incertitude sur une accuracy est d'environ 1 point (écart-type). Ne présentez pas l'ordre 2e / 3e comme un résultat solide.

**18. Comment détecte-t-on le surapprentissage ?**
> Quand l'erreur sur l'entraînement continue de baisser mais que l'erreur sur la validation remonte. Sur le CNN simple, la perte de validation est au plus bas à l'époque 9 (1,22), puis remonte à 1,49 à l'époque 17, alors que l'accuracy d'entraînement grimpe à 84 %.

**19. Qu'est-ce que vous amélioreriez en priorité ?**
> Le fine-tuning de MobileNetV2, c'est ce qui rapporterait le plus. Ensuite, utiliser tout le dataset, et régler le modèle régularisé : patience, pas d'apprentissage, augmentation plus légère. Et répéter chaque entraînement avec plusieurs graines.

**20. Qui a fait quoi ?**
> Préparez cette réponse **ensemble, avant l'oral**, avec la vraie répartition du travail. Elle doit être cohérente entre vous trois. Ne vous contredisez pas, et ne vous attribuez pas une partie que vous n'avez pas faite.

---

## E. Conseils pour la présentation

### Les chiffres à connaître par cœur (tous les trois)

| Modèle | Paramètres | Accuracy test | Ce qu'il montre |
|---|---|---|---|
| MobileNetV2 gelé | 2,27 M (12 810 entraînés) | **83,2 %** | Le transfer learning gagne nettement |
| CNN minimal | 5 418 | 56,8 % | Petit modèle, pas de par cœur, apprentissage lent (632 époques) |
| CNN simple | 315 722 | 55,7 % | Surapprentissage (84 % en entraînement contre ~58 % en validation) |
| CNN régularisé | 103 050 | 52,7 % | Plus de par cœur, mais arrêté trop tôt (validation instable) |

Repères sur les données et la méthode :
- **Données :** 8 000 images d'entraînement, 2 000 de validation, 2 000 de test, 10 classes équilibrées.
- **Méthode :** Adam (pas de 0,001), paquets de 128 images, early stopping avec une patience de 8, sauvegarde du meilleur modèle.

### Notions à réviser
- Convolution, filtre, pooling, couche dense, softmax.
- Fonction de perte (entropie croisée), rétropropagation, optimiseur Adam, époque, batch.
- Surapprentissage et régularisation : data augmentation, dropout, L1/L2, batch normalization, early stopping.
- Transfer learning : réseau gelé, et différence avec le fine-tuning.
- Validation et test ; accuracy, précision, rappel, F1 ; matrice de confusion.

### Pendant la démonstration
- **Préparez tout à l'avance :**
  - les onglets ouverts dans l'ordre de la partie A ;
  - le zoom du navigateur augmenté pour que le fond de la salle voie les figures ;
  - le Wi-Fi coupé, s'il n'est pas utile.
- **Courbes :** montrez du doigt l'écart entre la courbe d'entraînement et celle de validation. C'est l'argument visuel le plus fort.
- **Matrice de confusion :** pointez la diagonale, puis la case chien → chat.
- **Exemples mal classés :** choisissez-en un ou deux où l'erreur se comprend, par exemple un chat flou.
- **Ne relancez pas l'entraînement en direct.** C'est trop long et risqué.
- **Si on vous demande une prédiction en direct :** le modèle est sauvegardé dans `results/3_mobilenet_frozen.keras`. On peut le recharger et prédire en quelques secondes. Ne le faites que si vous l'avez répété avant.

### Pour l'oral lui-même
- **Répétez à voix haute, chronomètre en main.** Le script fait environ 10 minutes à un rythme posé. Si vous dépassez, raccourcissez les exemples, pas les idées clés.
- **Ne lisez pas.** Retenez les idées en gras, et le reste viendra avec vos mots.
- **Regardez le public**, pas l'écran. Quand vous montrez une figure, dites ce qu'il faut y voir.
- **Pendant que l'un parle, les deux autres écoutent.** Le professeur peut interroger n'importe qui sur n'importe quelle partie.
