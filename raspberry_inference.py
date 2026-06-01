#!/usr/bin/env python3
"""
raspberry_inference.py — LST Médical | YOLO26 | Raspberry Pi 4B
================================================================
Inférence temps réel optimisée pour Raspberry Pi 4B.
Modèle : ONNX FP32 exporté depuis YOLO26 (Ultralytics)
Caméra : USB (index 0) ou PiCamera via libcamera

Dépendances :
    pip3 install onnxruntime opencv-python-headless numpy psutil

Usage :
    python3 raspberry_inference.py --model models/best.onnx
    python3 raspberry_inference.py --model models/best.onnx --camera 0
    python3 raspberry_inference.py --model models/best.onnx --no-display   # headless
    python3 raspberry_inference.py --model models/best.onnx --imgsz 416
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    print("[ERREUR] pip3 install onnxruntime --break-system-packages")
    sys.exit(1)

# ── 9 Classes médicales LST ──────────────────────────────────────────────────
CLASSES = [
    "douleur",        # 0 – Mains croisées sur le ventre
    "fievre",         # 1 – Deux poings sur les joues
    "infirmiere",     # 2 – Main sur poitrine + index pointé
    "vertige",        # 3 – Index pointé vers la tempe
    "essoufflement",  # 4 – Main sur bouche + main sur ventre
    "vomissement",    # 5 – Deux mains vers le bas
    "nausee",         # 6 – Main sur la bouche fermée
    "fatigue",        # 7 – Bras croisés sur la poitrine
    "aide",           # 8 – Index pointé + geste appel
]

CLASSES_FR = {
    "douleur":       "Douleur",
    "fievre":        "Fièvre",
    "infirmiere":    "Infirmière",
    "vertige":       "Vertige",
    "essoufflement": "Essoufflement",
    "vomissement":   "Vomissement",
    "nausee":        "Nausée",
    "fatigue":       "Fatigue",
    "aide":          "Aide / Urgence",
}

COLORS = [
    (0, 100, 255), (0, 200, 255), (50, 255, 50),  (255, 100, 0), (255, 0, 150),
    (200, 0, 255), (0, 255, 200), (255, 200, 0),  (0, 50, 255),
]

# ── Paramètres optimisés Raspberry Pi 4B ─────────────────────────────────────
CONF_TH     = 0.50   # Seuil de confiance
IOU_TH      = 0.45   # Seuil NMS (si post-processing nécessaire)
SKIP_FRAMES = 2      # Inférence 1 frame sur 2 → économie CPU (~50%)
CAP_W       = 640
CAP_H       = 480


# ── Prétraitement letterbox (sans déformation) ────────────────────────────────
def letterbox(image, new_size):
    h, w = image.shape[:2]
    scale  = min(new_size / h, new_size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas  = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    pad_top  = (new_size - nh) // 2
    pad_left = (new_size - nw) // 2
    canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = resized
    # BGR → RGB, normalize, HWC → CHW, batch
    blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]
    return blob, scale, pad_top, pad_left


# ── Post-traitement (YOLO26 end-to-end NMS-free) ──────────────────────────────
def postprocess(outputs, orig_shape, scale, pad_top, pad_left):
    """
    Décode la sortie YOLO26.
    YOLO26 est NMS-free nativement, sortie shape : [1, 4+nc, N] ou [1, N, 4+nc]
    """
    preds = outputs[0]
    if preds.ndim == 3:
        preds = preds[0]  # [N, 4+nc] ou [4+nc, N]

    # Détecter l'orientation : si première dim = 4+nc → transposer
    if preds.shape[0] == (4 + len(CLASSES)):
        preds = preds.T  # → [N, 4+nc]

    oh, ow = orig_shape[:2]
    detections = []

    for pred in preds:
        scores  = pred[4:]
        cid     = int(np.argmax(scores))
        conf    = float(scores[cid])
        if conf < CONF_TH:
            continue

        cx, cy, bw, bh = pred[:4].tolist()
        # Supprimer le padding letterbox
        cx = (cx - pad_left) / scale
        cy = (cy - pad_top)  / scale
        bw /= scale
        bh /= scale

        x1 = max(0, int(cx - bw / 2))
        y1 = max(0, int(cy - bh / 2))
        x2 = min(ow, int(cx + bw / 2))
        y2 = min(oh, int(cy + bh / 2))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": cid,
            "class":    CLASSES[cid] if cid < len(CLASSES) else f"cls_{cid}",
            "conf":     conf,
            "bbox":     [x1, y1, x2, y2],
        })

    return detections


# ── Création session ONNX Runtime (optimisée 4 cœurs Pi 4B) ─────────────────
def create_session(model_path: str):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4       # Raspberry Pi 4B : 4 cœurs ARM Cortex-A72
    opts.inter_op_num_threads = 1
    opts.execution_mode       = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern   = True
    opts.enable_cpu_mem_arena = True

    sess = ort.InferenceSession(
        model_path, opts,
        providers=["CPUExecutionProvider"]
    )
    inp = sess.get_inputs()[0]
    print(f"  ✓ Modèle chargé  : {Path(model_path).name}")
    print(f"  ✓ Input shape    : {inp.shape}")
    print(f"  ✓ Input dtype    : {inp.type}")
    return sess


# ── Affichage et statistiques ──────────────────────────────────────────────────
class Display:
    def __init__(self):
        self.fps_buf  = []
        self.best_cls  = ""
        self.best_conf = 0.0
        self.frame_count = 0
        self.detect_count = 0

    def draw(self, frame, dets, lat_ms):
        h, w = frame.shape[:2]
        self.frame_count += 1

        fps_inst = 1000.0 / max(lat_ms, 1)
        self.fps_buf.append(fps_inst)
        if len(self.fps_buf) > 15:
            self.fps_buf.pop(0)
        avg_fps = float(np.mean(self.fps_buf))

        self.best_conf = 0.0
        if dets:
            self.detect_count += 1

        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            color = COLORS[d["class_id"] % len(COLORS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label   = f"{CLASSES_FR.get(d['class'], d['class'])} {d['conf']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            bg_y1 = max(0, y1 - th - 8)
            cv2.rectangle(frame, (x1, bg_y1), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            if d["conf"] > self.best_conf:
                self.best_cls  = d["class"]
                self.best_conf = d["conf"]

        # Bandeau d'état
        cv2.rectangle(frame, (0, h - 62), (w, h), (20, 20, 20), -1)
        cv2.putText(frame,
                    f"FPS:{avg_fps:.1f}  Lat:{lat_ms:.0f}ms  "
                    f"Det:{self.detect_count}/{self.frame_count}",
                    (8, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 150), 1)

        if self.best_cls:
            txt = f"→ {CLASSES_FR.get(self.best_cls, self.best_cls)}  ({self.best_conf:.0%})"
            cv2.putText(frame, txt, (8, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

        cv2.putText(frame, "YOLOv26 LST Medical",
                    (w - 200, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        return frame


# ── Pipeline principal ────────────────────────────────────────────────────────
def run(args):
    print("=" * 58)
    print("  LST Médical — YOLOv26 | Raspberry Pi 4B")
    print("=" * 58)
    print(f"  Modèle     : {args.model}")
    print(f"  Résolution : {args.imgsz}×{args.imgsz}")
    print(f"  Skip frames: 1/{SKIP_FRAMES}")
    print(f"  Conf seuil : {CONF_TH}")
    print(f"  Affichage  : {'non (headless)' if args.no_display else 'oui'}\n")

    # ─ Charger le modèle ──────────────────────────────────────────────────────
    sess       = create_session(args.model)
    input_name = sess.get_inputs()[0].name

    # ─ Warmup (3 passes) ──────────────────────────────────────────────────────
    print("  Warmup…", end="", flush=True)
    dummy = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
    for _ in range(3):
        sess.run(None, {input_name: dummy})
    print(" ✓\n")

    # ─ Ouvrir la caméra ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAP_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
    cap.set(cv2.CAP_PROP_FPS,         30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # Réduire la latence

    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la caméra {args.camera}")
        print("  → Essayer : --camera 0  ou  --camera 1")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Caméra     : {args.camera} ({actual_w}×{actual_h})")
    print("▶ Démarrage… [Q] pour quitter\n")

    disp       = Display()
    frame_cnt  = 0
    last_dets  = []
    lat_ms     = 0.0
    t_start    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame perdue, nouvelle tentative…")
            time.sleep(0.01)
            continue

        frame_cnt += 1

        # ─ Inférence (1 frame sur SKIP_FRAMES) ────────────────────────────
        if frame_cnt % SKIP_FRAMES == 0:
            t0 = time.perf_counter()

            blob, scale, pad_top, pad_left = letterbox(frame, args.imgsz)
            outputs   = sess.run(None, {input_name: blob})
            last_dets = postprocess(outputs, frame.shape, scale, pad_top, pad_left)

            lat_ms = (time.perf_counter() - t0) * 1000

            if last_dets:
                best = max(last_dets, key=lambda d: d["conf"])
                print(
                    f"  [f{frame_cnt:05d}] {CLASSES_FR.get(best['class'], best['class']):<18s}"
                    f"  conf={best['conf']:.3f}  lat={lat_ms:.0f}ms"
                )

        # ─ Affichage ──────────────────────────────────────────────────────
        if not args.no_display:
            out = disp.draw(frame.copy(), last_dets, lat_ms)
            cv2.imshow("LST Médical — YOLOv26 Raspberry Pi 4B", out)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        else:
            # Mode headless : afficher les stats toutes les 100 frames
            if frame_cnt % 100 == 0:
                elapsed = time.time() - t_start
                global_fps = frame_cnt / elapsed
                print(f"  → {frame_cnt} frames | {global_fps:.1f} FPS global")

    # ─ Fin ────────────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"\n✓ Arrêt après {frame_cnt} frames en {elapsed:.1f}s "
          f"({frame_cnt/elapsed:.1f} FPS global)")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="LST Médical YOLO26 — Inférence Raspberry Pi 4B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python3 raspberry_inference.py --model models/best.onnx
  python3 raspberry_inference.py --model models/best.onnx --camera 1
  python3 raspberry_inference.py --model models/best.onnx --imgsz 416
  python3 raspberry_inference.py --model models/best.onnx --no-display
        """
    )
    p.add_argument("--model",      required=True,
                   help="Chemin vers best.onnx (exporté depuis YOLO26)")
    p.add_argument("--camera",     type=int, default=0,
                   help="Index caméra (0=USB par défaut, 1=second port)")
    p.add_argument("--imgsz",      type=int, default=320,
                   help="Résolution d'inférence (320 recommandé pour Pi 4B)")
    p.add_argument("--conf",       type=float, default=CONF_TH,
                   help="Seuil de confiance (défaut: 0.50)")
    p.add_argument("--no-display", action="store_true",
                   help="Mode headless (sans écran)")
    args = p.parse_args()

    global CONF_TH
    CONF_TH = args.conf

    if not Path(args.model).exists():
        print(f"[ERREUR] Modèle introuvable : {args.model}")
        print("  → Copier best.onnx depuis le PC :")
        print("    scp best.onnx pi@raspberrypi.local:~/lst_yolo26/models/")
        sys.exit(1)

    run(args)


if __name__ == "__main__":
    main()
