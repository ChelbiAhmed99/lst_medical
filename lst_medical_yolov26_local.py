"""
LST Médical — YOLOv26 — Exécution Locale
Langue des Signes Tunisienne | 9 classes médicales

Classes : douleur, fievre, infirmiere, vertige, essoufflement,
          vomissement, nausee, fatigue, aide

Pré-requis :
    pip install 'ultralytics>=8.4.0' matplotlib seaborn scikit-learn pandas pyyaml torch

Usage :
    python lst_medical_yolov26_local.py
"""

import os
import shutil
import random
import yaml
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

DATASET_ROOT  = Path('/home/choubi/Desktop/lst_project_Mariem/lst_dataset')
PROJECT_NAME  = str(DATASET_ROOT.parent / 'runs' / 'lst_medical')
YAML_PATH     = str(DATASET_ROOT.parent / 'lst_dataset.yaml')

MODEL_SIZE    = 'n'       # 'n' (nano) recommandé pour Raspberry Pi | 's' pour plus de précision
EPOCHS        = 1
BATCH         = 16
IMGSZ         = 640
DEVICE        = '0' if torch.cuda.is_available() else 'cpu'
RUN_NAME      = f'yolo26{MODEL_SIZE}_lst'

CLASSES = [
    'douleur', 'fievre', 'infirmiere', 'vertige', 'essoufflement',
    'vomissement', 'nausee', 'fatigue', 'aide'
]


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 0 — Vérification GPU / CPU
# ──────────────────────────────────────────────────────────────────────────────

def check_device():
    print('=' * 55)
    print('  ÉTAPE 0 — Vérification de l\'environnement')
    print('=' * 55)
    print(f'PyTorch version : {torch.__version__}')
    print(f'CUDA available  : {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU             : {torch.cuda.get_device_name(0)}')
        print(f'VRAM            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} Go')
    else:
        print('ℹ️  Entraînement sur CPU (plus lent). Installez CUDA pour utiliser le GPU.')
    print()


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 1 — Vérification Ultralytics / YOLO26
# ──────────────────────────────────────────────────────────────────────────────

def check_ultralytics():
    print('=' * 55)
    print('  ÉTAPE 1 — Vérification Ultralytics / YOLO26')
    print('=' * 55)
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f'Ultralytics version : {ultralytics.__version__}')
        try:
            m = YOLO(f'yolo26{MODEL_SIZE}.pt')
            print(f'✅ YOLO26{MODEL_SIZE.upper()} disponible !')
            del m
        except Exception as e:
            print(f'⚠️  YOLO26 non disponible : {e}')
            print('   → Vérifiez que ultralytics >= 8.4.0 est bien installé.')
    except ImportError:
        print('❌ Ultralytics non installé. Lancez :')
        print('   pip install "ultralytics>=8.4.0"')
        raise
    print()


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 2 — Vérification du dataset & split automatique
# ──────────────────────────────────────────────────────────────────────────────

def check_or_split_dataset(root: Path, train_ratio=0.7, val_ratio=0.2):
    print('=' * 55)
    print('  ÉTAPE 2 — Préparation du Dataset')
    print('=' * 55)

    if not root.exists():
        print(f'❌ Dataset introuvable : {root}')
        print('   → Vérifiez le chemin DATASET_ROOT dans la configuration.')
        raise FileNotFoundError(root)

    train_imgs = root / 'images' / 'train'
    val_imgs   = root / 'images' / 'val'

    if train_imgs.exists() and val_imgs.exists():
        n_train = len(list(train_imgs.glob('*.jpg'))) + len(list(train_imgs.glob('*.png')))
        n_val   = len(list(val_imgs.glob('*.jpg')))   + len(list(val_imgs.glob('*.png')))
        print(f'✅ Dataset déjà divisé : {n_train} train, {n_val} val')
    else:
        # Chercher les images dans une structure plate (par classe)
        all_imgs = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            all_imgs.extend(root.rglob(ext))

        if not all_imgs:
            print('⚠️  Aucune image trouvée. Vérifiez la structure du dataset.')
            return

        print(f'🔀 {len(all_imgs)} images trouvées → Split automatique...')
        random.seed(42)
        random.shuffle(all_imgs)

        n = len(all_imgs)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        splits = {
            'train': all_imgs[:n_train],
            'val':   all_imgs[n_train:n_train + n_val],
            'test':  all_imgs[n_train + n_val:]
        }

        for split_name, split_imgs in splits.items():
            img_dir = root / 'images' / split_name
            lbl_dir = root / 'labels' / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for img_path in split_imgs:
                shutil.copy(img_path, img_dir / img_path.name)
                lbl_path = img_path.with_suffix('.txt')
                if lbl_path.exists():
                    shutil.copy(lbl_path, lbl_dir / lbl_path.name)

            print(f'  {split_name:5s} : {len(split_imgs):4d} images → {img_dir}')

        print('✅ Split terminé !')

    # Statistiques par classe
    print('\n📊 Statistiques du dataset :')
    for split in ['train', 'val', 'test']:
        lbl_dir = root / 'labels' / split
        if not lbl_dir.exists():
            continue
        counts = {c: 0 for c in CLASSES}
        for lbl in lbl_dir.glob('*.txt'):
            for line in lbl.read_text().strip().splitlines():
                parts = line.split()
                if parts:
                    cid = int(parts[0])
                    if cid < len(CLASSES):
                        counts[CLASSES[cid]] += 1
        total = sum(counts.values())
        print(f'  [{split:5s}] {total:4d} annotations')
        max_count = max(counts.values()) if counts.values() else 1
        for cls, cnt in counts.items():
            bar = '█' * (cnt // max(max_count // 20, 1))
            print(f'    {cls:>16s} : {cnt:4d} {bar}')

    # Contenu du dataset
    print(f'\nContenu du dataset ({root}) :')
    for p in sorted(root.rglob('*')):
        if p.is_dir():
            files_count = len(list(p.glob('*.*')))
            print(f'  {p.relative_to(root)}/ ({files_count} fichiers)')
    print()


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 3 — Création du dataset.yaml
# ──────────────────────────────────────────────────────────────────────────────

def create_yaml():
    print('=' * 55)
    print('  ÉTAPE 3 — Création du dataset.yaml')
    print('=' * 55)

    dataset_config = {
        'path': str(DATASET_ROOT.resolve()),
        'train': 'images/train',
        'val':   'images/val',
        'test':  'images/test',
        'nc': 9,
        'names': {
            0: 'douleur',
            1: 'fievre',
            2: 'infirmiere',
            3: 'vertige',
            4: 'essoufflement',
            5: 'vomissement',
            6: 'nausee',
            7: 'fatigue',
            8: 'aide'
        }
    }

    with open(YAML_PATH, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)

    print(f'✅ dataset.yaml créé : {YAML_PATH}')
    print(open(YAML_PATH).read())
    print()


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 4 — Entraînement YOLO26
# ──────────────────────────────────────────────────────────────────────────────

def train():
    from ultralytics import YOLO

    print('=' * 55)
    print('  ÉTAPE 4 — Entraînement YOLO26')
    print('=' * 55)
    print(f'Modèle   : yolo26{MODEL_SIZE}.pt')
    print(f'Epochs   : {EPOCHS}')
    print(f'Batch    : {BATCH}')
    print(f'Résol.   : {IMGSZ}')
    print(f'Device   : {DEVICE}')
    print(f'Dataset  : {YAML_PATH}')
    print()

    model = YOLO(f'yolo26{MODEL_SIZE}.pt')

    results = model.train(
        data            = YAML_PATH,
        epochs          = EPOCHS,
        patience        = 30,
        batch           = BATCH,
        imgsz           = IMGSZ,
        device          = DEVICE,
        project         = PROJECT_NAME,
        name            = RUN_NAME,
        exist_ok        = True,
        pretrained      = True,
        optimizer       = 'MuSGD',
        lr0             = 0.01,
        lrf             = 0.01,
        momentum        = 0.937,
        weight_decay    = 0.0005,
        warmup_epochs   = 3,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.1,
        box             = 7.5,
        cls             = 0.5,
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.4,
        degrees         = 15.0,
        translate       = 0.1,
        scale           = 0.5,
        flipud          = 0.0,
        fliplr          = 0.5,
        mosaic          = 1.0,
        mixup           = 0.1,
        copy_paste      = 0.1,
        erasing         = 0.4,
        close_mosaic    = 10,
        amp             = True,
        workers         = 4,
        save            = True,
        verbose         = True,
        plots           = True,
        seed            = 42,
    )

    best_pt = f'{PROJECT_NAME}/{RUN_NAME}/weights/best.pt'
    print(f'\n✅ Entraînement terminé. Meilleurs poids : {best_pt}')
    print()
    return best_pt


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 5 — Évaluation finale
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(best_pt):
    from ultralytics import YOLO

    print('=' * 55)
    print('  ÉTAPE 5 — Évaluation finale')
    print('=' * 55)

    model_eval = YOLO(best_pt)
    metrics = model_eval.val(
        data      = YAML_PATH,
        imgsz     = IMGSZ,
        device    = DEVICE,
        plots     = True,
        save_json = True,
    )

    map50   = metrics.box.map50 * 100
    map5095 = metrics.box.map   * 100
    prec    = metrics.box.mp    * 100
    recall  = metrics.box.mr    * 100
    f1      = 2 * prec * recall / (prec + recall + 1e-9)

    print('\n' + '=' * 55)
    print('  RÉSULTATS FINAUX — LST Médical (9 classes)')
    print('=' * 55)
    print(f'  mAP@50    : {map50:.2f}%   (seuil PFE ≥ 80%)')
    print(f'  mAP@50-95 : {map5095:.2f}%   (seuil PFE ≥ 60%)')
    print(f'  Précision : {prec:.2f}%   (seuil PFE ≥ 80%)')
    print(f'  Rappel    : {recall:.2f}%   (seuil PFE ≥ 75%)')
    print(f'  F1-Score  : {f1:.2f}%   (seuil PFE ≥ 78%)')
    print('=' * 55)

    ok = (map50 >= 80 and map5095 >= 60 and prec >= 80 and recall >= 75)
    if ok:
        print('\n  ✅ Modèle qualifié pour déploiement Raspberry Pi !')
    else:
        print('\n  ⚠️  Améliorations recommandées :')
        if map50   < 80: print('    • Plus de données (≥ 300 images/classe)')
        if prec    < 80: print('    • Augmenter le seuil de confiance (conf=0.6)')
        if recall  < 75: print('    • Vérifier la qualité des annotations')
        if map5095 < 60: print('    • Augmenter les epochs ou tester yolo26s')

    print()
    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 6 — Affichage des métriques et graphiques
# ──────────────────────────────────────────────────────────────────────────────

def show_metrics(metrics):
    print('=' * 55)
    print('  ÉTAPE 6 — Métriques et graphiques')
    print('=' * 55)

    val_dir = Path(f'{PROJECT_NAME}/{RUN_NAME}')

    def show_plot(path, title=''):
        p = Path(path)
        if p.exists():
            img = mpimg.imread(str(p))
            plt.figure(figsize=(10, 7))
            plt.imshow(img)
            plt.title(title, fontsize=14, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            out_path = str(p).replace('.png', '_display.png')
            plt.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.show()
            print(f'✅ {title} — sauvegardé : {out_path}')
        else:
            print(f'⚠️  Fichier non trouvé : {p}')

    show_plot(val_dir / 'confusion_matrix.png',            'Confusion Matrix')
    show_plot(val_dir / 'confusion_matrix_normalized.png', 'Confusion Matrix — Normalisée')
    show_plot(val_dir / 'F1_curve.png',                    'F1-Confidence Curve')
    show_plot(val_dir / 'P_curve.png',                     'Precision-Confidence Curve')
    show_plot(val_dir / 'R_curve.png',                     'Recall-Confidence Curve')
    show_plot(val_dir / 'PR_curve.png',                    'Precision-Recall Curve')

    # Courbes d'entraînement
    results_csv = val_dir / 'results.csv'
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        fig.suptitle('Courbes d\'entraînement — YOLOv26 LST Médical', fontsize=15, fontweight='bold')

        plots = [
            ('train/box_loss',       'Train Box Loss',   'Loss',  axes[0, 0]),
            ('train/cls_loss',       'Train Class Loss', 'Loss',  axes[0, 1]),
            ('val/box_loss',         'Val Box Loss',     'Loss',  axes[0, 2]),
            ('metrics/mAP50(B)',     'mAP@50',           'mAP',   axes[1, 0]),
            ('metrics/mAP50-95(B)',  'mAP@50-95',        'mAP',   axes[1, 1]),
            ('metrics/precision(B)', 'Précision',        'Score', axes[1, 2]),
        ]

        for col, title, ylabel, ax in plots:
            if col in df.columns:
                ax.plot(df['epoch'], df[col], linewidth=2, color='royalblue')
                ax.set_title(title, fontweight='bold')
                ax.set_xlabel('Epoch')
                ax.set_ylabel(ylabel)
                ax.grid(True, alpha=0.3)
            else:
                ax.set_title(f'{title} (N/A)')

        plt.tight_layout()
        curve_path = str(DATASET_ROOT.parent / 'training_curves.png')
        plt.savefig(curve_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f'✅ Courbes sauvegardées : {curve_path}')
    else:
        print(f'⚠️  results.csv non trouvé : {results_csv}')

    # Récapitulatif des fichiers générés
    print('\n📁 Fichiers générés par l\'entraînement :')
    target_files = [
        'confusion_matrix.png', 'confusion_matrix_normalized.png',
        'F1_curve.png', 'P_curve.png', 'R_curve.png', 'PR_curve.png',
        'results.png', 'results.csv',
        'weights/best.pt', 'weights/last.pt',
    ]
    for f in target_files:
        p = val_dir / f
        status = '✅' if p.exists() else '❌'
        size   = f'  ({p.stat().st_size / 1024:.0f} Ko)' if p.exists() else ''
        print(f'  {status}  {f}{size}')

    # Métriques par classe
    print('\n📊 Métriques par classe :')
    if hasattr(metrics, 'box'):
        per_class = metrics.box.ap_class_index
        aps = metrics.box.ap50
        for i, cid in enumerate(per_class):
            cls_name = CLASSES[cid] if cid < len(CLASSES) else f'cls_{cid}'
            bar = '█' * int(aps[i] * 20)
            print(f'  {cls_name:>16s} : AP@50 = {aps[i] * 100:.1f}% {bar}')
    print()


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 7 — Export ONNX (pour Raspberry Pi 4B)
# ──────────────────────────────────────────────────────────────────────────────

def export_onnx(best_pt):
    from ultralytics import YOLO

    print('=' * 55)
    print('  ÉTAPE 7 — Export ONNX (Raspberry Pi 4B)')
    print('=' * 55)

    model_export = YOLO(best_pt)

    print('⚙️  Export ONNX FP32...')
    onnx_path = model_export.export(
        format   = 'onnx',
        imgsz    = 320,     # 320px recommandé pour Raspberry Pi
        opset    = 12,
        simplify = True,
        dynamic  = False,
    )
    print(f'✅ ONNX exporté : {onnx_path}')
    onnx_size = os.path.getsize(onnx_path) / 1024 / 1024
    print(f'   Taille ONNX : {onnx_size:.1f} Mo')
    print()
    return onnx_path


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 8 — Packaging pour Raspberry Pi
# ──────────────────────────────────────────────────────────────────────────────

def package_for_raspberry(best_pt, onnx_path):
    print('=' * 55)
    print('  ÉTAPE 8 — Packaging pour Raspberry Pi')
    print('=' * 55)

    export_dir = DATASET_ROOT.parent / 'lst_raspberry_package'
    export_dir.mkdir(exist_ok=True)

    shutil.copy(best_pt,   export_dir / 'best.pt')
    shutil.copy(onnx_path, export_dir / 'best.onnx')
    shutil.copy(YAML_PATH, export_dir / 'dataset.yaml')

    run_path = Path(f'{PROJECT_NAME}/{RUN_NAME}')
    for fig in ['confusion_matrix.png', 'confusion_matrix_normalized.png',
                'F1_curve.png', 'P_curve.png', 'R_curve.png', 'PR_curve.png',
                'results.png', 'results.csv']:
        src = run_path / fig
        if src.exists():
            shutil.copy(src, export_dir / fig)

    curves = DATASET_ROOT.parent / 'training_curves.png'
    if curves.exists():
        shutil.copy(curves, export_dir / 'training_curves.png')

    archive_path = str(DATASET_ROOT.parent / 'lst_yolo26_package')
    shutil.make_archive(archive_path, 'zip', export_dir)

    print(f'\n📦 Archive créée : {archive_path}.zip')
    print(f'   Contenu :')
    for f in sorted(export_dir.iterdir()):
        print(f'   - {f.name} ({f.stat().st_size / 1024:.0f} Ko)')

    print('\n📋 Pour déployer sur Raspberry Pi 4B :')
    print(f'   scp {archive_path}.zip pi@raspberrypi.local:~/lst_yolo26/')
    print()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    check_device()
    check_ultralytics()
    check_or_split_dataset(DATASET_ROOT)
    create_yaml()

    best_pt  = train()
    metrics  = evaluate(best_pt)
    show_metrics(metrics)
    onnx_path = export_onnx(best_pt)
    package_for_raspberry(best_pt, onnx_path)

    print('=' * 55)
    print('  ✅ Pipeline LST Médical terminé avec succès !')
    print('=' * 55)
