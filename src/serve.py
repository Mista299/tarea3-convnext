"""
Demostracion interactiva de ConvNeXt: servidor local + frontend.

Expone:
  GET  /                 -> el frontend (web/index.html)
  GET  /api/stats        -> metricas, curvas, matriz de confusion, comparacion
  GET  /api/sample?index=N -> prediccion sobre una imagen del conjunto de prueba
  POST /api/predict      -> {"image": "data:image/png;base64,..."} -> prediccion + Grad-CAM

Solo usa la libreria estandar para el servidor (no hace falta instalar nada mas).

Uso:
    python src/serve.py --port 8000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD  # noqa: E402
from gradcam import GradCAM, overlay_cam  # noqa: E402
from model import build_model  # noqa: E402

WEB = ROOT / "web"
RESULTS = ROOT / "results"
MEAN = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
STD = torch.tensor(CIFAR10_STD).view(3, 1, 1)
SIZE = 256  # lado de las imagenes que se devuelven al frontend


# --------------------------------------------------------------------------- #
#  Modelo
# --------------------------------------------------------------------------- #
class Demo:
    """Carga el modelo una vez y lo usa para predecir."""

    def __init__(self, run: Path, model_name: str | None = None):
        self.run = run
        ckpt_path = run / "final_best.pth"
        if not ckpt_path.exists():
            ckpt_path = run / "best.pth"
        if not ckpt_path.exists():
            raise SystemExit(f"No se encuentra checkpoint en {run}")
        if model_name is None:
            model_name = json.loads((run / "summary.json").read_text())["model"]
        self.model_name = model_name
        self.model = build_model(model_name, num_classes=len(CIFAR10_CLASSES))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        # Grad-CAM sobre la etapa 2 (la ultima con resolucion espacial util: 4x4)
        self.cam = GradCAM(self.model, stage=-3)

        self._test_ds = None

    # -- datos -------------------------------------------------------------- #
    @property
    def test_dataset(self):
        """CIFAR-10 de prueba en PIL (sin transform: el preprocesado lo hace predict)."""
        if self._test_ds is None:
            from data import CIFAR10Local
            self._test_ds = CIFAR10Local(root=str(ROOT / "data"), train=False,
                                        transform=None, download=False)
        return self._test_ds

    # -- prediccion --------------------------------------------------------- #
    def predict(self, img: Image.Image, with_cam: bool = True) -> dict:
        """Predice sobre una imagen PIL y devuelve el resultado + el mapa Grad-CAM."""
        x = _preprocess(img)
        t0 = time.time()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = F.softmax(logits.detach(), dim=1)[0]
        order = torch.argsort(probs, descending=True)

        cam = None
        if with_cam:
            cam, _ = self.cam(x, int(order[0]))

        time_ms = (time.time() - t0) * 1000
        preview_img = img.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        preview = _png_b64(preview_img)
        overlay = _png_b64(overlay_cam(preview_img, cam)) if cam is not None else None

        return {
            "prediction": CIFAR10_CLASSES[int(order[0])],
            "confidence": float(probs[order[0]]),
            "top": [{"label": CIFAR10_CLASSES[int(i)], "prob": float(probs[int(i)])}
                    for i in order[:5]],
            "preview": preview,
            "cam": overlay,
            "time_ms": round(time_ms, 1),
        }

    def predict_index(self, index: int) -> dict:
        img, label = self.test_dataset[index]
        res = self.predict(img)
        res["true_label"] = CIFAR10_CLASSES[int(label)]
        res["index"] = index
        res["correct"] = res["true_label"] == res["prediction"]
        return res


# --------------------------------------------------------------------------- #
#  Utilidades de imagen
# --------------------------------------------------------------------------- #
def _preprocess(img: Image.Image) -> torch.Tensor:
    """Ajusta cualquier imagen a 32x32 y la normaliza como en el entrenamiento."""
    arr = np.asarray(img.convert("RGB").resize((32, 32), Image.BILINEAR),
                      dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    return ((t - MEAN) / STD).unsqueeze(0)


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _jet(x: np.ndarray) -> np.ndarray:
    """Mapa de calor 'jet' aproximado, sin depender de matplotlib."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


# --------------------------------------------------------------------------- #
#  Datos para las estadisticas
# --------------------------------------------------------------------------- #
def build_stats() -> dict:
    def read(rel):
        try:
            return json.loads((RESULTS / rel).read_text())
        except Exception:
            return None

    ev = read("evaluation.json")
    sum_next = read("convnext_cifar/summary.json")
    sum_cnn = read("cnn_block_cifar/summary.json")
    h_next = read("convnext_cifar/history.json")
    h_cnn = read("cnn_block_cifar/history.json")

    n_common = 0
    if h_next and h_cnn and h_next.get("val_acc") and h_cnn.get("val_acc"):
        n_common = min(len(h_next["val_acc"]), len(h_cnn["val_acc"]))

    stats = {
        "classes": CIFAR10_CLASSES,
        "kpi": {
            "test_acc": ev["accuracy"] if ev else None,
            "macro_f1": ev["macro_f1"] if ev else None,
            "epochs": sum_next.get("epochs") if sum_next else None,
            "train_size": sum_next.get("train_size") if sum_next else None,
            "time_s": sum_next.get("total_time_s") if sum_next else None,
            "params_M": sum_next.get("params_M") if sum_next else None,
            "gmacs_G": sum_next.get("gmacs_G") if sum_next else None,
            "best_epoch": sum_next.get("best_epoch") if sum_next else None,
        },
        "per_class": ev["per_class"] if ev else None,
        "confusion": ev["confusion_matrix"] if ev else None,
        "top_confusions": ev["top_confusions"] if ev else [],
        "history": h_next,
        "control": {
            "history": h_cnn,
            "params_M": sum_cnn.get("params_M") if sum_cnn else None,
            "gmacs_G": sum_cnn.get("gmacs_G") if sum_cnn else None,
            "test_acc": sum_cnn.get("test_acc") if sum_cnn else None,
            "epochs": sum_cnn.get("epochs") if sum_cnn else None,
        },
        "common_epoch": n_common,
    }
    return stats


# --------------------------------------------------------------------------- #
#  Servidor
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    demo: Demo = None  # se inyecta al arrancar

    def log_message(self, fmt, *args):  # silencia el log por request
        pass

    # -- utilidades --------------------------------------------------------- #
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200):
        self._send(code, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def _file(self, rel: str):
        path = (WEB / rel).resolve()
        if not str(path).startswith(str(WEB.resolve())) or not path.exists():
            self._send(404, b"no encontrado", "text/plain")
            return
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        self._send(200, path.read_bytes(), ctype)

    # -- rutas -------------------------------------------------------------- #
    def do_GET(self):
        from urllib.parse import parse_qs, urlparse
        url = urlparse(self.path)
        q = parse_qs(url.query)

        if url.path in ("/", "/index.html"):
            self._file("index.html")
        elif url.path.startswith("/static/"):
            self._file(url.path[len("/static/"):])
        elif url.path == "/api/stats":
            self._json(build_stats())
        elif url.path == "/api/sample":
            idx = int(q.get("index", ["0"])[0]) % 10000
            self._json(self.demo.predict_index(idx))
        else:
            self._send(404, b"no encontrado", "text/plain")

    def do_POST(self):
        from urllib.parse import urlparse
        url = urlparse(self.path)
        if url.path != "/api/predict":
            self._send(404, b"no encontrado", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            raw = base64.b64decode(payload["image"].split(",", 1)[-1])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            self._json(self.demo.predict(img))
        except Exception as exc:
            self._json({"error": str(exc)}, 400)


class Server(ThreadingHTTPServer):
    allow_reuse_address = True   # permite reiniciar el servidor sin esperar


def main() -> None:
    p = argparse.ArgumentParser(description="Demo web de ConvNeXt")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--run", default=str(RESULTS / "convnext_cifar"))
    p.add_argument("--model", default=None)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()

    print("Cargando el modelo...")
    Handler.demo = Demo(Path(args.run), args.model)
    print(f"  modelo: {Handler.demo.model_name}")

    srv = Server((args.host, args.port), Handler)
    print(f"\n  Demo de ConvNeXt en  http://{args.host}:{args.port}\n")
    print("  Ctrl+C para salir.\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")


if __name__ == "__main__":
    main()
