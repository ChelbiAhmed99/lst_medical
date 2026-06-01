# 🤟 LST Médical — YOLOv26 — Guide Complet

**Langue des Signes Tunisienne | 9 classes médicales | Sans Roboflow**

---

## 📋 Vue d'ensemble du projet

| Élément | Détail |
|---------|--------|
| Modèle | **YOLO26n** (Ultralytics, Sep 2025) |
| Classes | 9 gestes médicaux (douleur, fièvre, infirmière…) |
| Entraînement | Google Colab T4 GPU |
| Déploiement | Raspberry Pi 4B (ONNX Runtime) |
| Dataset | Local — **aucun Roboflow** |

---

## 🗂️ Structure des fichiers

```
lst_yolo26/
├── LST_Medical_YOLOv26_Colab.ipynb  ← Notebook Colab (entraînement + métriques)
├── raspberry_inference.py            ← Inférence Raspberry Pi 4B
├── install_raspberry.sh              ← Script d'installation Pi
├── collect_images.py                 ← Collecte du dataset sans Roboflow
├── dataset.yaml                      ← Config dataset YOLO26
└── README.md                         ← Ce fichier
```

---

## ⚡ Caractéristiques de YOLO26

- **NMS-free natif** : pas de post-processing → latence réduite
- **Sans DFL** : export simplifié pour edge devices
- **Optimiseur MuSGD** : convergence plus rapide
- **43% plus rapide** que YOLO11 sur CPU

---

## 📦 PARTIE 1 — Préparation du Dataset (sans Roboflow)

### Étape 1 : Collecter les images

```bash
# Lister les classes et descriptions des gestes
python3 collect_images.py --list

# Collecter 300 images pour chaque classe
python3 collect_images.py --class douleur --count 300
python3 collect_images.py --class fievre  --count 300
# ... répéter pour les 9 classes ...

# Ou collecter toutes les classes d'un coup
python3 collect_images.py --all --count 300
```

Les images sont sauvegardées dans `lst_dataset/images/raw/<classe>/`

### Étape 2 : Annoter les images avec LabelImg

```bash
pip install labelImg
labelImg lst_dataset/images/raw/douleur
```

> Dans LabelImg :
> - Format : **YOLO**
> - Sauvegarder dans : `lst_dataset/labels/raw/douleur/`
> - Dessiner un rectangle autour de la **main/geste** pour chaque image

### Étape 3 : Diviser en train/val/test

```bash
# Génère automatiquement : 70% train / 20% val / 10% test
python3 collect_images.py --split

# Vérifier les statistiques
python3 collect_images.py --stats
```

### Structure finale attendue

```
lst_dataset/
  images/
    train/   ← ~210 images/classe × 9 = ~1890
    val/     ← ~60  images/classe × 9 = ~540
    test/    ← ~30  images/classe × 9 = ~270
  labels/
    train/   ← annotations .txt format YOLO
    val/
    test/
```

---

## 🚀 PARTIE 2 — Entraînement sur Google Colab

### Étape 1 : Ouvrir le notebook

1. Aller sur [colab.research.google.com](https://colab.research.google.com)
2. **Fichier → Importer un notebook → Uploader** `LST_Medical_YOLOv26_Colab.ipynb`

### Étape 2 : Activer le GPU T4

```
Menu : Exécution → Modifier le type d'exécution → GPU → T4
```

### Étape 3 : Préparer l'archive du dataset

Créer une archive `lst_dataset.zip` de votre dossier `lst_dataset/` :

```bash
# Sur votre PC
zip -r lst_dataset.zip lst_dataset/
```

### Étape 4 : Exécuter le notebook cellule par cellule

| Cellule | Action |
|---------|--------|
| 0 | Vérification GPU |
| 1 | Installation `ultralytics>=8.4.0` (YOLO26) |
| 2 | Upload du ZIP et extraction |
| 3 | Split automatique si nécessaire |
| 4 | Création `dataset.yaml` |
| **5** | **Entraînement YOLO26n (150 epochs)** |
| 6 | Évaluation finale (mAP, F1, Precision, Recall) |
| 7a–7h | Affichage de toutes les courbes et métriques |
| 8 | Export ONNX pour Raspberry Pi |
| 9 | Téléchargement de l'archive complète |

### Métriques générées automatiquement

| Fichier | Description |
|---------|-------------|
| `confusion_matrix.png` | Matrice de confusion |
| `confusion_matrix_normalized.png` | Matrice normalisée |
| `F1_curve.png` | Courbe F1-Confidence |
| `P_curve.png` | Courbe Precision-Confidence |
| `R_curve.png` | Courbe Recall-Confidence |
| `PR_curve.png` | Courbe Precision-Recall |
| `training_curves.png` | Loss + mAP par epoch |

### Seuils de validation PFE

| Métrique | Seuil minimum |
|----------|---------------|
| mAP@50 | ≥ 80% |
| mAP@50-95 | ≥ 60% |
| Précision | ≥ 80% |
| Rappel | ≥ 75% |
| F1-Score | ≥ 78% |

---

## 🍓 PARTIE 3 — Déploiement Raspberry Pi 4B

### Prérequis matériel

- Raspberry Pi 4B (4 Go RAM recommandés)
- Raspberry Pi OS 64-bit **Bookworm** (aarch64)
- Caméra USB **ou** PiCamera officielle
- Connexion Internet pour l'installation

### Étape 1 : Installer les dépendances

```bash
# Copier install_raspberry.sh sur le Pi puis :
bash install_raspberry.sh
```

Ce script installe :
- OpenCV (headless)
- ONNX Runtime (ARM64 officiel)
- NumPy, psutil, PyYAML

### Étape 2 : Copier le modèle

```bash
# Depuis votre PC (après avoir téléchargé l'archive Colab) :
scp best.onnx pi@raspberrypi.local:~/lst_yolo26/models/

# Vérifier :
ssh pi@raspberrypi.local "ls -lh ~/lst_yolo26/models/"
```

### Étape 3 : Lancer l'inférence

```bash
cd ~/lst_yolo26

# Caméra USB, affichage activé
python3 raspberry_inference.py --model models/best.onnx

# Caméra USB, résolution 416px (plus précis)
python3 raspberry_inference.py --model models/best.onnx --imgsz 416

# Mode headless (SSH sans écran)
python3 raspberry_inference.py --model models/best.onnx --no-display

# Deuxième caméra
python3 raspberry_inference.py --model models/best.onnx --camera 1

# Seuil de confiance personnalisé
python3 raspberry_inference.py --model models/best.onnx --conf 0.6
```

### Performances attendues sur Pi 4B

| Résolution | FPS estimé | Latence |
|------------|-----------|---------|
| 320×320 | ~8–12 FPS | ~80–120ms |
| 416×416 | ~4–7 FPS | ~140–250ms |

*(avec skip-frame=2 activé, fluidité visuelle ≈ 2×)*

### Commandes utiles

```bash
# Vérifier l'utilisation CPU pendant l'inférence
htop

# Vérifier la température (éviter >80°C)
vcgencmd measure_temp

# Lister les caméras disponibles
v4l2-ctl --list-devices

# Lancer en arrière-plan avec tmux
tmux new -s lst
python3 raspberry_inference.py --model models/best.onnx
# Ctrl+B puis D pour détacher
```

---

## ❓ Dépannage

| Problème | Solution |
|---------|---------|
| `ModuleNotFoundError: ultralytics` | `pip install 'ultralytics>=8.4.0'` |
| `YOLO26 not found` | Vérifier `ultralytics.__version__ >= 8.4.0` |
| Caméra inaccessible Pi | `v4l2-ctl --list-devices` pour trouver l'index |
| FPS trop bas | Réduire `--imgsz 320` ou augmenter `SKIP_FRAMES` |
| RAM insuffisante | Utiliser `yolo26n` (nano) et `--imgsz 320` |
| `onnxruntime` manquant | `pip3 install onnxruntime --break-system-packages` |

---

## 📖 Références

- YOLO26 official docs: https://docs.ultralytics.com/models/yolo26
- Ultralytics GitHub: https://github.com/ultralytics/ultralytics
- LabelImg (annotation): https://github.com/HumanSignal/labelImg
- ONNX Runtime ARM: https://onnxruntime.ai/
