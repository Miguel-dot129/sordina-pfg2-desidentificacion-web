"""
validate_schema.py — Paso 2 de Hito 1 (PFG 2 / SORDINA)
=======================================================
Valida que un documento JSON (o una lista de documentos) cumple estrictamente
el contrato `sordina-spans/0.1`:
  1. Validación estructural contra `python/schema/sordina-spans-0.1.json` (JSON Schema).
  2. Reglas semánticas de la Guía de trabajo:
     - Offsets válidos: 0 <= start < end <= text_length (en puntos de código Unicode).
     - Lista `spans` ordenada por `start` ascendente y SIN solapes (`prev.end <= curr.start`).
     - Identificadores `id` únicos dentro del documento.
     - Consistencia de `strategy` y `replacement` (ambos null o ambos no null).
     - En componentes `pfg2-*`, presencia obligatoria de `segmentation` con ventanas válidas.

Uso como script (autoprueba con el ejemplo oficial de la Guía y casos malformados):
    python/.venv/Scripts/python.exe python/validate_schema.py

Uso para validar un archivo JSON generado por Python o el navegador:
    python/.venv/Scripts/python.exe python/validate_schema.py ruta/al/archivo.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "sordina-spans-0.1.json"


def load_validator(schema_path: Path = SCHEMA_PATH) -> Draft202012Validator:
    """Carga el JSON Schema oficial local y devuelve un validador Draft 2020-12."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_sordina_document(doc: dict[str, Any], validator: Draft202012Validator | None = None) -> list[str]:
    """
    Valida un único documento `sordina-spans/0.1`.
    Devuelve una lista de mensajes de error (vacía `[]` si el documento es 100 % válido).
    """
    if validator is None:
        validator = load_validator()

    errors: list[str] = []

    # 1. Validación estructural con JSON Schema
    for err in sorted(validator.iter_errors(doc), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"[Schema] {loc}: {err.message}")

    # Si faltan campos básicos de estructura, devolvemos ya los errores de esquema
    if errors:
        return errors

    # 2. Reglas semánticas de la Guía de trabajo (págs. 2-3)
    text_length: int = doc["text_length"]
    component: str = doc["producer"]["component"]

    # En el banco PFG 2, `segmentation` debe estar siempre presente
    if component.startswith("pfg2-"):
        if "segmentation" not in doc or not isinstance(doc["segmentation"], list) or len(doc["segmentation"]) == 0:
            errors.append("[Semántica] En componentes pfg2-*, el campo `segmentation` debe estar presente y no vacío.")

    if "segmentation" in doc:
        for idx, win in enumerate(doc["segmentation"]):
            if not (0 <= win["start"] <= win["end"] <= text_length):
                errors.append(
                    f"[Semántica] segmentation[{idx}] fuera de rango: [{win['start']}, {win['end']}) con text_length={text_length}"
                )

    seen_ids: set[str] = set()
    prev_start = -1
    prev_end = -1

    for idx, sp in enumerate(doc["spans"]):
        sp_id = sp["id"]
        start = sp["start"]
        end = sp["end"]

        # ID único dentro del documento
        if sp_id in seen_ids:
            errors.append(f"[Semántica] spans[{idx}]: id duplicado '{sp_id}'.")
        seen_ids.add(sp_id)

        # Intervalo semiabierto válido [start, end) dentro de [0, text_length]
        if not (0 <= start < end <= text_length):
            errors.append(
                f"[Semántica] spans[{idx}] ({sp_id}): rango inválido [{start}, {end}) para text_length={text_length}."
            )

        # Ordenado por `start` ascendente
        if start < prev_start:
            errors.append(
                f"[Semántica] spans[{idx}] ({sp_id}): no ordenado por start ({start} < {prev_start})."
            )

        # Sin solapes entre spans consecutivos
        if prev_end > start:
            errors.append(
                f"[Semántica] spans[{idx}] ({sp_id}): solape detectado (anterior terminaba en {prev_end} > start {start})."
            )

        # Coherencia entre strategy y replacement
        if sp["strategy"] is None and sp["replacement"] is not None:
            errors.append(f"[Semántica] spans[{idx}] ({sp_id}): si strategy es null, replacement debe ser null.")
        if sp["strategy"] is not None and sp["replacement"] is None:
            errors.append(f"[Semántica] spans[{idx}] ({sp_id}): si strategy no es null, replacement no puede ser null.")

        prev_start = start
        prev_end = end

    return errors


def _run_self_test() -> int:
    """Prueba el validador con el ejemplo oficial de la Guía (págs. 3-4) y 3 casos inválidos."""
    validator = load_validator()

    # Ejemplo oficial exacto de la Guía de trabajo (págs. 3-4)
    official_example = {
        "schema_version": "sordina-spans/0.1",
        "doc_id": "fixture-0001",
        "text_sha256": "7e6d5c3cbc46ec27c0a6d9d5d8930792cc51b2414102e07cc4b7d77183849104",
        "text_length": 56,
        "producer": {
            "component": "pfg2-browser",
            "version": "0.3.0",
            "model_id": "OpenMed/OpenMed-PII-Spanish-ClinicalE5-Small-33M-v1",
            "model_sha256": "9000efc1f033e07c7d3b079f810377e74b52fc953a0eb07ac18ac5d67fced187",
            "quantization": "fp32",
            "runtime": "ort-web-wasm",
            "runtime_version": "1.20.0",
        },
        "created_at": "2026-12-11T10:00:00Z",
        "segmentation": [{"start": 0, "end": 56}],
        "spans": [
            {
                "id": "s1",
                "start": 0,
                "end": 5,
                "entity_class": "PERSONA",
                "entity_label": None,
                "detector": "ner",
                "confidence": 0.97,
                "strategy": "surrogate",
                "replacement": "Lucía",
                "status": "proposed",
            },
            {
                "id": "s2",
                "start": 10,
                "end": 17,
                "entity_class": "EDAD",
                "entity_label": None,
                "detector": "rule",
                "confidence": None,
                "strategy": "generalize",
                "replacement": "entre 30 y 39 años",
                "status": "proposed",
            },
            {
                "id": "s3",
                "start": 27,
                "end": 35,
                "entity_class": "LUGAR",
                "entity_label": None,
                "detector": "ner",
                "confidence": 0.88,
                "strategy": "mask",
                "replacement": "[LUGAR]",
                "status": "proposed",
            },
            {
                "id": "s4",
                "start": 42,
                "end": 55,
                "entity_class": "FECHA",
                "entity_label": None,
                "detector": "rule",
                "confidence": None,
                "strategy": "generalize",
                "replacement": "en 2024",
                "status": "proposed",
            },
        ],
    }

    errs_ok = validate_sordina_document(official_example, validator)
    assert errs_ok == [], f"El ejemplo oficial debería ser válido, errores: {errs_ok}"
    print("[OK] Caso 1: Ejemplo oficial de la Guía pasa el validador.")

    # Caso inválido 1: se cuela el texto original (invariante de privacidad rota)
    bad_privacy = dict(official_example, text="Marta, de 34 años...")
    errs_priv = validate_sordina_document(bad_privacy, validator)
    assert len(errs_priv) > 0, "Debería rechazar campos extra como `text`."
    print(f"[OK] Caso 2: Rechaza campo extra `text` -> {errs_priv[0]}")

    # Caso inválido 2: dos spans solapados
    bad_overlap = json.loads(json.dumps(official_example))
    bad_overlap["spans"][1]["start"] = 3  # solapa con s1 [0, 5)
    errs_ov = validate_sordina_document(bad_overlap, validator)
    assert len(errs_ov) > 0, "Debería rechazar spans solapados."
    print(f"[OK] Caso 3: Rechaza solape entre spans -> {errs_ov[0]}")

    # Caso inválido 3: offset fuera de rango (> text_length)
    bad_range = json.loads(json.dumps(official_example))
    bad_range["spans"][-1]["end"] = 99
    errs_rg = validate_sordina_document(bad_range, validator)
    assert len(errs_rg) > 0, "Debería rechazar end > text_length."
    print(f"[OK] Caso 4: Rechaza offset fuera de rango -> {errs_rg[0]}")

    print("\nAutoprueba del validador sordina-spans/0.1 superada (4/4).")
    return 0


def main() -> int:
    if len(sys.argv) == 1:
        return _run_self_test()

    validator = load_validator()
    target = Path(sys.argv[1])
    payload = json.loads(target.read_text(encoding="utf-8"))
    docs = payload if isinstance(payload, list) else [payload]

    total_errors = 0
    for i, doc in enumerate(docs):
        errs = validate_sordina_document(doc, validator)
        if errs:
            total_errors += len(errs)
            print(f"[ERROR] Documento #{i} ({doc.get('doc_id', '?')}):")
            for e in errs:
                print(f"   - {e}")

    if total_errors == 0:
        print(f"[OK] {len(docs)} documento(s) validados sin errores contra sordina-spans/0.1.")
        return 0
    print(f"[FALLO] Se encontraron {total_errors} error(es) en {len(docs)} documento(s).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
