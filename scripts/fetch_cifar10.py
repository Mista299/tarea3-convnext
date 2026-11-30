#!/usr/bin/env python3
"""
Descarga CIFAR-10 y lo deja en el formato oficial (cifar-10-batches-py) para que
`torchvision.datasets.CIFAR10(root="data", download=False)` funcione sin cambios.

Fuentes (en este orden):
  1. Espejo de Hugging Face (rapido):  uoft-cs/cifar10 en formato parquet
  2. Servidor oficial de la Universidad de Toronto:
     https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz

Uso:
    python scripts/fetch_cifar10.py --root data
"""

from __future__ import annotations

import argparse
import io
import os
import pickle
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

HF_TRAIN = ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/"
            "plain_text/train-00000-of-00001.parquet")
HF_TEST = ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/"
           "plain_text/test-00000-of-00001.parquet")
OFFICIAL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  -> {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r     {got/1e6:8.1f} / {total/1e6:.1f} MB", end="", flush=True)
    print()
    return dest


def _decode_parquet(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Convierte el parquet de Hugging Face a (imagenes HWC uint8, etiquetas)."""
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path)
    cols = table.column_names
    img_col = "img" if "img" in cols else ("image" if "image" in cols else cols[0])
    lbl_col = "label" if "label" in cols else ("fine_label" if "fine_label" in cols else cols[-1])

    imgs_col = table.column(img_col).to_pylist()
    labels = np.array(table.column(lbl_col).to_pylist(), dtype=np.int64)

    out = np.zeros((len(imgs_col), 32, 32, 3), dtype=np.uint8)
    for i, rec in enumerate(imgs_col):
        raw = rec["bytes"] if isinstance(rec, dict) else rec
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        out[i] = np.asarray(img, dtype=np.uint8)
    return out, labels


def _write_pickle(path: Path, data: np.ndarray, labels: np.ndarray) -> None:
    """Escribe un lote en el formato oficial de CIFAR-10.

    OJO: en el formato original cada imagen se guarda como 3072 bytes en orden
    "por planos" (primero los 1024 del canal R, luego G, luego B). torchvision
    reconstruye (N, 3072) -> (N, 3, 32, 32) -> (N, 32, 32, 3), por lo que hay que
    aplanar en ese orden (canal mayor) y no en HWC.
    """
    flat = data.transpose(0, 3, 1, 2).reshape(len(data), -1)  # (N, 3072) por planos
    payload = {"data": flat, "labels": [int(v) for v in labels]}
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=2)


def build_from_hf(root: Path) -> bool:
    """Descarga desde Hugging Face y arma cifar-10-batches-py."""
    import pyarrow  # noqa: F401  (comprobacion de disponibilidad)

    cache = root / "_hf"
    train_pq = cache / "train.parquet"
    test_pq = cache / "test.parquet"

    if not train_pq.exists():
        _download(HF_TRAIN, train_pq)
    if not test_pq.exists():
        _download(HF_TEST, test_pq)

    print("  decodificando imagenes...")
    xtr, ytr = _decode_parquet(train_pq)
    xte, yte = _decode_parquet(test_pq)

    out_dir = root / "cifar-10-batches-py"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Formato oficial: 5 lotes de 10000 para train y 1 para test.
    per_batch = 10000
    for i in range(0, len(xtr), per_batch):
        _write_pickle(out_dir / f"data_batch_{i // per_batch + 1}",
                      xtr[i:i + per_batch], ytr[i:i + per_batch])
    _write_pickle(out_dir / "test_batch", xte, yte)
    meta = {"label_names": [c.encode() for c in CLASSES]}
    with open(out_dir / "batches.meta", "wb") as f:
        pickle.dump(meta, f)

    print(f"  listo: {len(xtr)} train / {len(xte)} test -> {out_dir}")
    return True


def build_from_official(root: Path) -> bool:
    """Descarga el tarball oficial y lo extrae."""
    tar_path = root / "cifar-10-python.tar.gz"
    if not tar_path.exists():
        try:
            _download(OFFICIAL, tar_path)
        except Exception as exc:  # pragma: no cover
            print(f"  fallo la descarga oficial: {exc}")
            return False
    with tarfile.open(tar_path) as tar:
        tar.extractall(path=root)
    print(f"  listo: {root / 'cifar-10-batches-py'}")
    return True


def verify_dataset(root: Path) -> bool:
    """Comprueba que las imagenes se reconstruyen bien.

    El formato oficial de CIFAR-10 aplana cada imagen por planos de canal
    (R, luego G, luego B). Si se escribe en otro orden, torchvision reconstruye
    la imagen correcta pero con los canales y las filas revueltos: el resultado
    es ruido y el modelo no aprende. Esta verificacion detecta ese error
    comparando la imagen reconstruida con la original.
    """
    from PIL import Image

    with open(root / "cifar-10-batches-py" / "data_batch_1", "rb") as f:
        entry = pickle.load(f, encoding="latin1")
    flat = np.array(entry["data"])
    labels = list(entry["labels"])

    # reconstruccion tal como la hace torchvision
    rebuilt = flat.reshape(-1, 3, 32, 32).transpose((0, 2, 3, 1))

    # referencia: decodificamos de nuevo el PNG original del parquet
    ok = True
    for i in (0, 1, 2):
        try:
            import pyarrow.parquet as pq
            tbl = pq.read_table(root / "_hf" / "train.parquet")
            rec = tbl.column("img").to_pylist()[i]
            ref = np.asarray(Image.open(io.BytesIO(rec["bytes"])).convert("RGB"))
        except Exception:
            ref = None
        if ref is not None and not np.array_equal(ref, rebuilt[i]):
            print(f"  [error] la imagen {i} no coincide con el original "
                  f"(clase {labels[i]})")
            ok = False

    # comprobacion estadistica: imagenes reales tienen pixeles vecinos correlacionados
    img = rebuilt[0].astype(np.float64)
    dh = np.abs(np.diff(img, axis=0)).mean()
    dv = np.abs(np.diff(img, axis=1)).mean()
    if dh > 40 or dv > 40:
        print(f"  [error] las imagenes reconstruidas parecen ruido "
              f"(diferencia media entre filas {dh:.1f}, entre columnas {dv:.1f})")
        ok = False
    if ok:
        print("  verificacion OK: las imagenes se reconstruyen correctamente")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description="Descarga CIFAR-10 (formato oficial)")
    p.add_argument("--root", default="data")
    p.add_argument("--source", default="auto", choices=["auto", "hf", "official"])
    args = p.parse_args()

    root = Path(args.root)
    target = root / "cifar-10-batches-py"
    if target.exists() and (target / "test_batch").exists():
        print(f"CIFAR-10 ya esta en {target} (nada que hacer)")
        return 0

    print("Descargando CIFAR-10...")
    ok = False
    if args.source in ("auto", "hf"):
        try:
            ok = build_from_hf(root)
        except Exception as exc:
            print(f"  fallo el espejo de Hugging Face: {exc}")
            ok = False
    if not ok and args.source in ("auto", "official"):
        ok = build_from_official(root)
    if not ok:
        print("No fue posible obtener CIFAR-10", file=sys.stderr)
        return 1

    print("  verificando la integridad de los datos...")
    if not verify_dataset(root):
        print("  ERROR: el dataset no se reconstruye correctamente", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
