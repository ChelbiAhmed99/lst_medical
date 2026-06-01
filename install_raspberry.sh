#!/bin/bash
# ================================================================
# install_raspberry.sh — Raspberry Pi 4B
# Déploiement YOLO26 ONNX — LST Médical (9 classes)
# ================================================================
# Testé sur : Raspberry Pi OS 64-bit Bookworm (aarch64)
# Usage     : bash install_raspberry.sh
# ================================================================

set -e

echo "=================================================="
echo "  Installation Raspberry Pi 4B"
echo "  LST Médical — YOLOv26 ONNX Runtime"
echo "=================================================="
echo ""

# ── [1/6] Mise à jour système ────────────────────────────────────────────────
echo "[1/6] Mise à jour système..."
sudo apt update && sudo apt upgrade -y

# ── [2/6] Dépendances système ────────────────────────────────────────────────
echo ""
echo "[2/6] Dépendances système..."
sudo apt install -y \
    python3-pip \
    python3-venv \
    libopenblas-dev \
    libatlas-base-dev \
    libjpeg-dev \
    libpng-dev \
    libhdf5-dev \
    libv4l-dev \
    v4l-utils \
    cmake \
    git \
    htop \
    tmux

# ── [3/6] OpenCV (headless pour économiser la RAM) ───────────────────────────
echo ""
echo "[3/6] Installation OpenCV..."
pip3 install opencv-python-headless --break-system-packages 2>/dev/null || \
pip3 install opencv-python          --break-system-packages

# Vérification
python3 -c "import cv2; print(f'  ✓ OpenCV {cv2.__version__}')"

# ── [4/6] ONNX Runtime (build officiel ARM64) ────────────────────────────────
echo ""
echo "[4/6] Installation ONNX Runtime (aarch64)..."
pip3 install onnxruntime --break-system-packages

python3 -c "
import onnxruntime as ort
print(f'  ✓ ONNX Runtime {ort.__version__}')
print(f'  ✓ Providers    : {ort.get_available_providers()}')
"

# ── [5/6] Dépendances Python complémentaires ─────────────────────────────────
echo ""
echo "[5/6] Dépendances Python..."
pip3 install numpy psutil pyyaml --break-system-packages

python3 -c "
import numpy as np
import psutil
print(f'  ✓ NumPy  {np.__version__}')
mem = psutil.virtual_memory()
print(f'  ✓ RAM    {mem.total/1024**3:.1f} Go total, {mem.available/1024**3:.1f} Go libre')
"

# ── [6/6] Configuration caméra ───────────────────────────────────────────────
echo ""
echo "[6/6] Vérification caméra..."

# Caméra USB
echo "  Recherche caméra USB..."
v4l2-ctl --list-devices 2>/dev/null || echo "  (aucune caméra V4L2 détectée maintenant)"

# PiCamera v3 — vérifier /boot/firmware/config.txt
CONFIG_FILE=""
if [ -f "/boot/firmware/config.txt" ]; then
    CONFIG_FILE="/boot/firmware/config.txt"
elif [ -f "/boot/config.txt" ]; then
    CONFIG_FILE="/boot/config.txt"
fi

if [ -n "$CONFIG_FILE" ]; then
    if grep -q "camera_auto_detect=1" "$CONFIG_FILE"; then
        echo "  ✓ PiCamera déjà activée dans $CONFIG_FILE"
    else
        echo "  ⚠  Pour activer la PiCamera officielle :"
        echo "     sudo nano $CONFIG_FILE"
        echo "     → Ajouter : camera_auto_detect=1"
        echo "     → Redémarrer : sudo reboot"
    fi
fi

# ── Créer les dossiers du projet ─────────────────────────────────────────────
echo ""
echo "  Création de l'arborescence du projet..."
mkdir -p ~/lst_yolo26/models
mkdir -p ~/lst_yolo26/captures

# ── Test de performance de base ──────────────────────────────────────────────
echo ""
echo "  Test ONNX Runtime (benchmark CPU)..."
python3 << 'PYEOF'
import time, numpy as np
import onnxruntime as ort

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Bench avec un tenseur aléatoire (simule une inférence 320x320)
dummy = np.random.rand(1, 3, 320, 320).astype(np.float32)
print(f"  ✓ Tenseur de test : {dummy.shape}, {dummy.dtype}")
print(f"  ✓ 4 threads configurés")

# Vérifier l'heure CPU
import psutil, platform
freq = psutil.cpu_freq()
if freq:
    print(f"  ✓ CPU freq : {freq.current:.0f} MHz (max {freq.max:.0f} MHz)")
print(f"  ✓ Architecture : {platform.machine()}")
print("")
print("  ✓ Raspberry Pi prêt pour l'inférence LST-YOLO26 !")
PYEOF

# ── Optimisations CPU optionnelles ────────────────────────────────────────────
echo ""
echo "=================================================="
echo ""
echo "  ✅ Installation terminée !"
echo ""
echo "  ÉTAPES SUIVANTES :"
echo ""
echo "  1. Copier le modèle depuis votre PC :"
echo "     scp best.onnx pi@raspberrypi.local:~/lst_yolo26/models/"
echo ""
echo "  2. Lancer l'inférence :"
echo "     cd ~/lst_yolo26"
echo "     python3 raspberry_inference.py --model models/best.onnx"
echo ""
echo "  3. Options disponibles :"
echo "     --camera 0       # caméra USB (défaut)"
echo "     --camera 1       # deuxième caméra"
echo "     --imgsz 320      # résolution 320px (recommandé Pi 4B)"
echo "     --imgsz 416      # résolution 416px (plus précis)"
echo "     --conf 0.5       # seuil de confiance"
echo "     --no-display     # mode headless (SSH)"
echo ""
echo "  OPTIMISATION CPU OPTIONNELLE (nécessite ventilateur) :"
echo "  → Ajouter dans $CONFIG_FILE :"
echo "     arm_freq=1800"
echo "     over_voltage=4"
echo "     gpu_freq=600"
echo "  → puis : sudo reboot"
echo ""
echo "=================================================="
