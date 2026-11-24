"""SHA-256 de los modelos entrenados, para verificar que el archivo descargado es el del equipo.

    python -m src.utils.checksums              # escribe experiments/checkpoints/SHA256SUMS.txt
    python -m src.utils.checksums --verificar  # compara los archivos con ese listado

Publica SHA256SUMS.txt junto al Release ``modelos-v1`` y verifica antes de usar un .pt descargado.
"""
import argparse
import hashlib

from src.utils.config import PATHS

DIR = PATHS["checkpoints"]
LISTA = DIR / "SHA256SUMS.txt"
EXT = {".pt", ".pth", ".joblib"}


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar", action="store_true")
    args = ap.parse_args()
    if args.verificar:
        ok = True
        for linea in LISTA.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            esperado, nombre = linea.split(maxsplit=1)
            ruta = DIR / nombre.strip()
            estado = "FALTA" if not ruta.exists() else ("OK" if sha256(ruta) == esperado else "DISTINTO")
            ok &= estado == "OK"
            print(f"{estado:9s}{nombre.strip()}")
        raise SystemExit(0 if ok else 1)
    filas = [f"{sha256(p)}  {p.name}" for p in sorted(DIR.iterdir()) if p.suffix in EXT]
    LISTA.write_text("\n".join(filas) + "\n", encoding="utf-8")
    print("\n".join(filas))


if __name__ == "__main__":
    main()
