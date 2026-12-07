"""Regenera datos/catalogo.json a partir de los ficheros de datos/.

Conserva los campos editados a mano (tarea, descripcion, fuente, licencia, url)
y recalcula tamano y sha256. Uso: python herramientas/actualizar_catalogo.py
"""
import hashlib
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
CATALOGO = DATOS / "catalogo.json"
URL_BASE = "https://raw.githubusercontent.com/jmsocuellamos/ML4legos/main/"


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main():
    previo = {}
    if CATALOGO.exists():
        previo = {d["nombre"]: d for d in json.loads(CATALOGO.read_text("utf-8"))["conjuntos"]}
    conjuntos = []
    for ruta in sorted(DATOS.rglob("*")):
        if not ruta.is_file() or ruta.suffix in (".md", ".json"):
            continue
        rel = ruta.relative_to(RAIZ).as_posix()
        nombre = ruta.stem
        origen = "propio" if "/propios/" in rel else "externo"
        d = previo.get(nombre, {
            "nombre": nombre,
            "tarea": None,
            "descripcion": "",
            "fuente": origen,
            "licencia": "propia (BSD-3-Clause)" if origen == "propio" else "POR REVISAR",
            "url": URL_BASE + rel,
        })
        d.update({"fichero": rel, "formato": ruta.suffix.lstrip(".") or "txt",
                  "tamano_bytes": ruta.stat().st_size, "sha256": sha256(ruta)})
        conjuntos.append(d)
    CATALOGO.write_text(json.dumps({"version": 1, "conjuntos": conjuntos},
                                   ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"{len(conjuntos)} conjuntos en {CATALOGO.name}")


if __name__ == "__main__":
    main()
