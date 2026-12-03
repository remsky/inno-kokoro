"""Puente mínimo de cu project run para el inquilino qb81.

Archivo local sin modificaciones a los fuentes originales del autor.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if ROOT.name != "c.u_qb81__koko_sint" or not (ROOT / ".cu" / "project.toml").is_file():
    raise SystemExit("El puente no pertenece al inquilino qb81")
sys.path.insert(0, str(ROOT))
from tts_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
