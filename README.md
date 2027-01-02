# RoadSense

[English](#english) | [Français](#francais)

![Ground truth, zero-shot SegFormer-B2 and fine-tuned SegFormer-B0 on one test image per surface](results/qualitative_v0.png)

---

<a id="english"></a>

## English

**Do road segmentation models trained on European streets work on West African roads? And when they fail, is it because the road *looks* different, or because it does not fit their *definition* of a road?**

RoadSense is a small road segmentation dataset filmed in Abomey-Calavi (Benin), and a first study of how Cityscapes-trained models behave on it: asphalt, pavers, sand-covered pavers and unpaved sandy roads.

### V2: a good score can hide a dangerous defect (December 2026)

V1 asked whether European models work here. V2 asks **why they fail and how to correct them with few images**.

**Main result.** On our test images, SegFormer-B0 has a good road IoU, but it *fills* the area where it expects a road: it calls more than half of the objects pasted on the road "road". Fine-tuning on 74 local images, with random pieces of our own photos pasted on the road and labelled *not road*, reduces the share of missed objects from 37 % to 8 %, with almost no change in road IoU.

| Model | Road IoU | Real objects missed (%) | Plain boxes missed (%) | Decoys kept (%) |
| --- | --- | --- | --- | --- |
| zero-shot | 0.890 | 55.4 | 96.7 | 100 |
| `plain` | 0.914 [0.910, 0.921] | 37.2 [34.3, 39.9] | 54.2 [38.6, 67.6] | 96.9 |
| **`paste`** | 0.911 [0.900, 0.919] | **7.6 [6.6, 9.3]** | **27.9 [15.7, 36.1]** | 97.3 |
| `paste_scale` | 0.917 [0.907, 0.925] | 15.7 [14.4, 17.2] | 36.1 [23.3, 44.1] | 96.9 |

63 test images, input size 768 x 432, mean [lowest, highest] over 3 seeds. An object is *missed* when more than half of it is called road.

- `plain`: usual fine-tuning. `paste`: with pasted pieces. `paste_scale`: `paste`, plus the same answer required at two input sizes on images without annotation.
- **Real objects** are 16 cut-out photos (crate, barrel, wheel, chair, goat, chicken, dog, plastic bag), used only for the test. Authors and licences: [real_objects_credits.csv](v2/phase4/real_objects_credits.csv).
- **Decoys** are pieces of road pasted on the road. They must stay road: this checks that the model does not simply detect the pasting.

**The same test on three models.** We repeated the experiment with a larger SegFormer and with DeepLabV3+, a convolutional model. The three models have the same defect, and pasted pieces reduce it for all of them ([executed notebook](v2/phase4/roadsense_adapt_models_run1.ipynb)).

| Model | IoU zero-shot | IoU `plain` | IoU `paste` | Missed zero-shot (%) | Missed `plain` (%) | Missed `paste` (%) |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer-B0 | 0.890 | 0.911 | 0.905 | 55.4 | 34.9 [33.6, 36.4] | **6.4 [5.6, 6.8]** |
| SegFormer-B2 | 0.899 | 0.925 | 0.926 | 63.9 | 32.6 [28.2, 35.8] | **1.7 [1.2, 2.3]** |
| DeepLabV3+ (ResNet-50) | 0.846 | 0.892 | 0.868 | 57.0 | 50.9 [45.7, 55.5] | **7.4 [5.6, 10.5]** |

*Missed* = real objects, same protocol as above. This is a new run, so the B0 values differ slightly from the first table. The correction is not free for every model:

- DeepLabV3+ loses 0.024 of road IoU from `plain` to `paste`, and keeps fewer decoys (94.4 % to 88.6 %).
- On the largest plain boxes (20 % of the image height), B2 misses more with `paste` than with `plain` (26.9 % against 5.8 %). We do not know why yet.
- B2 misses fewer real objects than B0, but their road IoU ranges overlap: we cannot say that B2 is better on the road itself.

**Other findings**

- **Input size matters.** Zero-shot, the best overall size is 768 x 432 (B0 0.890, B2 0.899), against 0.863 and 0.880 at 1536 x 864.
- **The rider is called road.** On pavers, the zero-shot errors are mostly extra road; on the pictures we checked, it lies on the rider's jacket, hand and mirror.
- **What did not work.** Requiring the same answer at two sizes did not reduce the gap between sizes, and more objects were missed than with `paste` alone.

**What this does not show**

- The objects are real but *pasted*, without shadow or matching light. Photos of real obstacles are still needed.
- Very small objects remain hard: 68 % of the boxes with a height of 4 % of the image are still missed with `paste`.
- One city, 63 test images, a learning rate that was not tuned for each model, no comparison with other methods. This is not a safety validation for driving.

**Related work.** Pasting objects is not new: [Lis et al.](https://arxiv.org/abs/2012.13633) train a separate obstacle detector, and [PEBAL](https://arxiv.org/abs/2111.12264) retrains the end of the segmentation model. Here the pieces come only from the local photos, without any external dataset.

**Training data.** 74 of the 83 annotated training images. The notebook leaves out 8 images filmed in the streets of the test set (they were part of V1 training) and 1 image of sand-covered pavers, a surface kept unseen.

### V1: key findings (October 2026)

- **No collapse.** SegFormer models trained on Cityscapes reach a pooled road IoU of 0.86 (B0) and 0.88 (B2) zero-shot. Unpaved roads are the hardest surface.
- **A definition gap, not only an appearance gap.** On unpaved roads, most road pixels the models miss are labelled `sidewalk` (41 % for B0, 59 % for B2): the model sees a flat ground surface but does not call it a road.
- **59 local images are enough to beat a 6x larger model.** Fine-tuned on 59 annotated images, SegFormer-B0 reaches 0.903, above the zero-shot B2 (0.880). The gain is concentrated on unpaved roads (+0.09). *V2 note: part of this gain comes from the input size. At 768 x 432 for all, the scores are 0.890 (B0), 0.899 (B2) and 0.903 (fine-tuned).*
- **Asphalt barely changes**, in dry or rainy conditions, even though rain is absent from the training set.

### V1: results

Pooled road IoU on the test set (63 images, binary road / background):

| Surface | Test images | B0 zero-shot | B2 zero-shot | B0 fine-tuned |
| --- | --- | --- | --- | --- |
| unpaved | 23 | 0.816 | 0.847 | **0.904** |
| asphalt | 21 | 0.847 | 0.868 | 0.845 |
| sand_covered_pavers | 10 | 0.966 | 0.971 | 0.977 |
| pavers | 8 | 0.884 | 0.844 | 0.934 |
| mixed | 1 | 0.990 | 0.988 | 0.958 |
| **All** | **63** | **0.863** | **0.880** | **0.903** |

Where the missed road pixels go (zero-shot, % of missed road pixels, main classes):

| Surface | B0 | B2 |
| --- | --- | --- |
| unpaved | sidewalk 41, vegetation 39, building 14 | sidewalk 59, vegetation 19, wall 13 |
| asphalt | vegetation 58, sidewalk 11, building 9 | sidewalk 38, person 21, car 14 |
| pavers | person 31, car 24, sidewalk 23 | car 23, sidewalk 19, building 18, person 18 |
| sand_covered_pavers | vegetation 81, sidewalk 9 | vegetation 73, sidewalk 15 |

On pavers and asphalt, a large share of the misses go to `person`, `car` and `rider`: these are mostly disagreements at object boundaries. On sand-covered pavers the IoU is already 0.97, so the `vegetation` share concerns very few pixels.

Asphalt, dry vs rain (road IoU in %, SegFormer-B0):

| Weather | Test images | Zero-shot | Fine-tuned |
| --- | --- | --- | --- |
| dry | 13 | 80.0 | 78.4 |
| rain | 8 | 91.8 | 93.0 |

### V1: data

- 18 phone videos filmed in September and October 2026 in Abomey-Calavi, from a motorbike (often as a passenger) and on foot. Frames extracted at 1 per second, blurry and near-duplicate frames removed.
- 235 frames selected: **63 test** (one took back), **59 train**, **112 to pre-annotate**. Test frames come from videos or time blocks never used for training, to avoid near-duplicate leakage.
- Annotated by hand in CVAT with a single `road` label: any flat, continuous surface a motorbike or car can drive on, whatever the material. Full rules in [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md).
- Each frame is tagged with its surface type, lighting and weather ([data/index.csv](data/index.csv)).

**The images are not public yet**: they show people and licence plates that are not anonymised. A public release is planned after anonymisation. The data is available on request for research use.

### V1: method

1. **Zero-shot baseline.** `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` and `nvidia/segformer-b2-finetuned-cityscapes-1024-1024`, inference at 1536 x 864. A pixel is road when the predicted Cityscapes class is `road`. For each missed road pixel we record the class predicted instead.
2. **Fine-tuning.** SegFormer-B0 from the Cityscapes weights, 2-class head (background, road), 59 training images, AdamW (lr 6e-5, linear decay), batch 4, about 2,000 steps, random crop, flip and colour jitter, at 768 x 432. About 9 minutes on a Kaggle T4.
3. **Metric.** Pooled IoU per surface: intersections and unions are summed over the images of a group before dividing. Predictions are scored at the full 1080 x 1920 resolution.

Everything is in [notebooks/roadsense-v1.ipynb](notebooks/roadsense-v1.ipynb), with outputs kept so results can be read without running it.

### V1: limitations

- **One training run.** A previous run with the same recipe differed by up to 0.03 per surface (asphalt 0.813, unpaved 0.926). Smaller differences are not meaningful.
- **Small groups.** `mixed` has 1 test image and `pavers` 8. All rain images come from a single video, so weather and video are confounded.
- **Single annotator**, and the test set is small (63 images).
- Zero-shot and fine-tuned models are evaluated at different input sizes, each close to its training scale.

### Next steps

- Photos of real obstacles: the same street without, then with an object.
- New streets, mainly pavers and red earth.
- A second model (DeepLabV3+) to check whether the filling is specific to SegFormer.
- Cost curve: performance vs number of annotated images.

### Repository

```
ANNOTATION_GUIDE.md          annotation rules
notebooks/
  roadsense-v1.ipynb         baseline, fine-tuning, pre-annotation, asphalt analysis
data/
  index.csv                  one row per image: split, surface, lighting, weather
results/
  *.csv                      result tables
  qualitative_v0.png         qualitative figure
  preannotations_*.xml       pre-annotations for CVAT (CVAT 1.1 format)
scripts/                     frame extraction and dataset construction
v2/
  phase1/                    shape or texture?
  phase2/                    effect of the input size, and where the errors go
  obstacles/                 boxes pasted on the road
  roadsense_obstacles.ipynb  first obstacle test, on one image
  phase4/                    the correction (notebook to run on Kaggle, results)
  tools/                     import of CVAT annotations
```

### Author

Freud Arthur BOKOSSA, Bachelor student in Artificial Intelligence, IFRI, Université d'Abomey-Calavi (Benin).

### Licence

Code under the MIT licence. The licence does not cover the images, which are not distributed here.

---

<a id="francais"></a>

## Français

**Les modèles de segmentation de route entraînés sur des rues européennes fonctionnent-ils sur les routes d'Afrique de l'Ouest ? Et quand ils échouent, est-ce parce que la route *a l'air* différente, ou parce qu'elle ne correspond pas à leur *définition* d'une route ?**

RoadSense est un petit dataset de segmentation de route filmé à Abomey-Calavi (Bénin), accompagné d'une première étude du comportement des modèles entraînés sur Cityscapes : goudron, pavés, pavés recouverts de sable et pistes en terre sableuse.

### V2 : une bonne note peut cacher un défaut dangereux (décembre 2026)

La V1 demandait si les modèles européens marchent ici. La V2 demande **pourquoi ils se trompent, et comment les corriger avec peu d'images**.

**Résultat principal.** Sur nos images de test, SegFormer-B0 a une bonne IoU, mais il *remplit* la zone où il attend une route : il appelle « route » plus de la moitié des objets collés dessus. Un fine-tuning sur 74 images locales, avec des morceaux de nos propres photos collés sur la route et étiquetés « pas route », fait passer la part d'objets ratés de 37 % à 8 %, presque sans changer l'IoU.

| Modèle | IoU route | Vrais objets ratés (%) | Boîtes unies ratées (%) | Leurres gardés (%) |
| --- | --- | --- | --- | --- |
| zero-shot | 0.890 | 55.4 | 96.7 | 100 |
| `plain` | 0.914 [0.910, 0.921] | 37.2 [34.3, 39.9] | 54.2 [38.6, 67.6] | 96.9 |
| **`paste`** | 0.911 [0.900, 0.919] | **7.6 [6.6, 9.3]** | **27.9 [15.7, 36.1]** | 97.3 |
| `paste_scale` | 0.917 [0.907, 0.925] | 15.7 [14.4, 17.2] | 36.1 [23.3, 44.1] | 96.9 |

63 images de test, taille d'entrée 768 x 432, moyenne [plus bas, plus haut] sur 3 graines. Un objet est *raté* quand plus de la moitié est appelée route.

- `plain` : fine-tuning habituel. `paste` : avec des morceaux collés. `paste_scale` : `paste`, plus la même réponse demandée à deux tailles sur des images non annotées.
- Les **vrais objets** sont 16 photos découpées (caisse, tonneau, roue, chaise, chèvre, poule, chien, sac plastique), utilisées seulement pour le test. Auteurs et licences : [real_objects_credits.csv](v2/phase4/real_objects_credits.csv).
- Les **leurres** sont des morceaux de route collés sur la route. Ils doivent rester « route » : on vérifie ainsi que le modèle ne repère pas simplement le collage.

**Le même test sur trois modèles.** Nous avons répété l'expérience avec un SegFormer plus gros et avec DeepLabV3+, un modèle à convolutions. Les trois modèles ont le même défaut, et les morceaux collés le réduisent pour chacun ([notebook exécuté](v2/phase4/roadsense_adapt_models_run1.ipynb)).

| Modèle | IoU zero-shot | IoU `plain` | IoU `paste` | Ratés zero-shot (%) | Ratés `plain` (%) | Ratés `paste` (%) |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer-B0 | 0.890 | 0.911 | 0.905 | 55.4 | 34.9 [33.6, 36.4] | **6.4 [5.6, 6.8]** |
| SegFormer-B2 | 0.899 | 0.925 | 0.926 | 63.9 | 32.6 [28.2, 35.8] | **1.7 [1.2, 2.3]** |
| DeepLabV3+ (ResNet-50) | 0.846 | 0.892 | 0.868 | 57.0 | 50.9 [45.7, 55.5] | **7.4 [5.6, 10.5]** |

*Ratés* = vrais objets, même protocole que plus haut. C'est un nouveau lancement : les valeurs de B0 diffèrent donc un peu du premier tableau. La correction a parfois un prix :

- DeepLabV3+ perd 0.024 d'IoU route entre `plain` et `paste`, et garde moins de leurres (94.4 % à 88.6 %).
- Sur les plus grandes boîtes unies (20 % de la hauteur de l'image), B2 en rate plus avec `paste` qu'avec `plain` (26.9 % contre 5.8 %). Nous ne savons pas encore pourquoi.
- B2 rate moins de vrais objets que B0, mais leurs intervalles d'IoU route se chevauchent : on ne peut pas dire que B2 est meilleur sur la route elle-même.

**Autres résultats**

- **La taille d'entrée compte.** Sans entraînement local, la meilleure taille globale est 768 x 432 (B0 0.890, B2 0.899), contre 0.863 et 0.880 en 1536 x 864.
- **Le pilote est appelé route.** Sur les pavés, les erreurs zero-shot sont surtout de la route en trop ; sur les images vérifiées, elle se trouve sur le blouson, la main et le rétroviseur du pilote.
- **Ce qui n'a pas marché.** Demander la même réponse à deux tailles n'a pas réduit l'écart entre les tailles, et plus d'objets sont ratés qu'avec `paste` seul.

**Ce que cela ne montre pas**

- Les objets sont vrais mais *collés*, sans ombre ni lumière accordée. Il faut encore des photos de vrais obstacles.
- Les très petits objets restent difficiles : 68 % des boîtes de 4 % de la hauteur de l'image sont encore ratées avec `paste`.
- Une seule ville, 63 images de test, un taux d'apprentissage non réglé pour chaque modèle, pas de comparaison avec d'autres méthodes. Ce n'est pas une validation de sécurité pour la conduite.

**Travaux proches.** Coller des objets n'est pas nouveau : [Lis et al.](https://arxiv.org/abs/2012.13633) entraînent un détecteur d'obstacles séparé, et [PEBAL](https://arxiv.org/abs/2111.12264) réentraîne la fin du modèle de segmentation. Ici, les morceaux viennent seulement des photos locales, sans dataset externe.

**Données d'entraînement.** 74 des 83 images d'entraînement annotées. Le notebook écarte 8 images filmées dans les rues du test (elles faisaient partie de l'entraînement de la V1) et 1 image de pavé ensablé, une surface gardée jamais vue.

### V1 : résultats clés (octobre 2026)

- **Pas d'effondrement.** Les modèles SegFormer entraînés sur Cityscapes atteignent une IoU route poolée de 0.86 (B0) et 0.88 (B2) sans aucun entraînement local. Les pistes en terre sont la surface la plus difficile.
- **Un problème de définition, pas seulement d'apparence.** Sur les pistes en terre, la plupart des pixels de route ratés sont classés `sidewalk` (41 % pour B0, 59 % pour B2) : le modèle voit une surface plane, mais ne l'appelle pas route.
- **59 images locales suffisent pour battre un modèle 6 fois plus gros.** Fine-tuné sur 59 images annotées, SegFormer-B0 atteint 0.903, au-dessus de B2 zero-shot (0.880). Le gain se concentre sur les pistes en terre (+0.09). *Note V2 : une partie de ce gain vient de la taille d'entrée. En 768 x 432 pour tous, les scores sont 0.890 (B0), 0.899 (B2) et 0.903 (fine-tuné).*
- **Le goudron bouge à peine**, par temps sec comme sous la pluie, alors que la pluie est absente du jeu d'entraînement.

### V1 : résultats

IoU route poolée sur le jeu de test (63 images, route / fond) :

| Surface | Images de test | B0 zero-shot | B2 zero-shot | B0 fine-tuné |
| --- | --- | --- | --- | --- |
| unpaved (terre) | 23 | 0.816 | 0.847 | **0.904** |
| asphalt (goudron) | 21 | 0.847 | 0.868 | 0.845 |
| sand_covered_pavers (pavés ensablés) | 10 | 0.966 | 0.971 | 0.977 |
| pavers (pavés) | 8 | 0.884 | 0.844 | 0.934 |
| mixed (mixte) | 1 | 0.990 | 0.988 | 0.958 |
| **Total** | **63** | **0.863** | **0.880** | **0.903** |

Où partent les pixels de route ratés (zero-shot, en % des pixels ratés, classes principales) :

| Surface | B0 | B2 |
| --- | --- | --- |
| unpaved | sidewalk 41, vegetation 39, building 14 | sidewalk 59, vegetation 19, wall 13 |
| asphalt | vegetation 58, sidewalk 11, building 9 | sidewalk 38, person 21, car 14 |
| pavers | person 31, car 24, sidewalk 23 | car 23, sidewalk 19, building 18, person 18 |
| sand_covered_pavers | vegetation 81, sidewalk 9 | vegetation 73, sidewalk 15 |

Sur les pavés et le goudron, une grande part des erreurs va vers `person`, `car` et `rider` : ce sont surtout des désaccords au bord des objets. Sur les pavés ensablés, l'IoU est déjà de 0.97, donc la part `vegetation` concerne très peu de pixels.

Goudron, sec vs pluie (IoU route en %, SegFormer-B0) :

| Météo | Images de test | Zero-shot | Fine-tuné |
| --- | --- | --- | --- |
| sec | 13 | 80.0 | 78.4 |
| pluie | 8 | 91.8 | 93.0 |

### V1 : données

- 18 vidéos filmées au téléphone en septembre et octobre 2026 à Abomey-Calavi, depuis une moto (souvent en passager) et à pied. Images extraites à 1 par seconde, images floues et quasi doublons retirés.
- 235 images sélectionnées : **63 de test**(une retirée), **59 d'entraînement**, **112 à pré-annoter**. Les images de test viennent de vidéos ou de passages jamais utilisés pour l'entraînement, pour éviter les fuites entre images presque identiques.
- Annotation manuelle dans CVAT avec un seul label `road` : toute surface plane et continue sur laquelle une moto ou une voiture peut rouler, quel que soit le matériau. Règles complètes dans [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md) (en anglais).
- Chaque image est taguée avec son type de surface, l'éclairage et la météo ([data/index.csv](data/index.csv)).

**Les images ne sont pas encore publiques** : on y voit des personnes et des plaques d'immatriculation non anonymisées. Une publication est prévue après anonymisation. Les données sont disponibles sur demande pour un usage de recherche.

### V1 : méthode

1. **Point zéro (zero-shot).** `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` et `nvidia/segformer-b2-finetuned-cityscapes-1024-1024`, inférence en 1536 x 864. Un pixel est de la route quand la classe Cityscapes prédite est `road`. Pour chaque pixel de route raté, on enregistre la classe prédite à la place.
2. **Fine-tuning.** SegFormer-B0 à partir des poids Cityscapes, nouvelle tête à 2 classes (fond, route), 59 images d'entraînement, AdamW (lr 6e-5, décroissance linéaire), batch de 4, environ 2 000 itérations, recadrage aléatoire, miroir et variation de couleur, en 768 x 432. Environ 9 minutes sur un GPU T4 de Kaggle.
3. **Métrique.** IoU poolée par surface : les intersections et les unions sont additionnées sur toutes les images d'un groupe avant la division. Les prédictions sont évaluées à la pleine résolution 1080 x 1920.

Tout est dans [notebooks/roadsense-v1.ipynb](notebooks/roadsense-v1.ipynb) (en anglais), avec les sorties conservées pour lire les résultats sans le relancer.

### V1 : limites

- **Un seul entraînement.** Un run précédent avec la même recette différait jusqu'à 0.03 par surface (goudron 0.813, terre 0.926). Les écarts plus petits ne sont pas interprétables.
- **Petits groupes.** `mixed` n'a qu'une image de test et `pavers` 8. Toutes les images de pluie viennent d'une seule vidéo : l'effet de la météo et celui de la vidéo sont confondus.
- **Un seul annotateur**, et un jeu de test réduit (63 images).
- Les modèles zero-shot et fine-tuné sont évalués à des tailles d'entrée différentes, chacun proche de son échelle d'entraînement.

### Suite

- Photos de vrais obstacles : la même rue sans, puis avec un objet.
- De nouvelles rues, surtout du pavé et de la terre rouge.
- Un deuxième modèle (DeepLabV3+), pour voir si le remplissage est propre à SegFormer.
- Courbe de coût : performance en fonction du nombre d'images annotées.

### Organisation du dépôt

```
ANNOTATION_GUIDE.md          règles d'annotation
notebooks/
  roadsense-v1.ipynb         point zéro, fine-tuning, pré-annotation, analyse du goudron
data/
  index.csv                  une ligne par image : split, surface, éclairage, météo
results/
  *.csv                      tableaux de résultats
  qualitative_v0.png         figure qualitative
  preannotations_*.xml       pré-annotations pour CVAT (format CVAT 1.1)
scripts/                     extraction des images et construction du dataset
v2/
  phase1/                    forme ou texture ?
  phase2/                    effet de la taille d'entrée, et où vont les erreurs
  obstacles/                 boîtes collées sur la route
  roadsense_obstacles.ipynb  premier essai d'obstacles, sur une image
  phase4/                    la correction (notebook pour Kaggle, résultats)
  tools/                     import des annotations CVAT
```

### Auteur

Freud Arthur BOKOSSA, étudiant en Licence Intelligence Artificielle, IFRI, Université d'Abomey-Calavi (Bénin).

### Licence

Code sous licence MIT. La licence ne couvre pas les images, qui ne sont pas distribuées ici.
