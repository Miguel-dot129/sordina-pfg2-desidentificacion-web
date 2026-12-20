"""
run_reference.py — Paso 3 de Hito 1 (PFG 2 / SORDINA)
=====================================================
Genera la referencia oficial en Python sobre los 20 textos sintéticos de
`web/shared/synthetic_20.json` ejecutando DOS bandas de la comparativa:

  - Banda 1 (`python`):             modelo original en PyTorch (local, sin internet).
  - Banda 2 (`onnxruntime-python`): archivo `model.onnx` en ONNX Runtime Python (CPU).

Para cada texto:
  1. Normaliza el texto a Unicode NFC y elimina tildes si el modelo lo requiere (OpenMed).
  2. Tokeniza obteniendo `offset_mapping` en puntos de código Unicode.
  3. Ejecuta inferencia y decodifica BIO + subpalabras con `softmax`/`argmax`.
  4. Mapea `entity_label` -> `entity_class` usando `web/shared/label_map.json`.
  5. Resuelve posibles solapes (gana el span más largo) y emite `sordina-spans/0.1`.
  6. Valida cada uno de los 20 documentos con `validate_schema.py`.
  7. Compara Banda 1 vs. Banda 2 (F1 por span exacto + diferencia máxima en logits).

Regla de privacidad:
  Ni las salidas JSON ni el informe de comparación guardan el texto original ni fragmentos suyos.

Uso (desde `PFG - VSC/`):
    python/.venv/Scripts/python.exe python/run_reference.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import unicodedata
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from validate_schema import load_validator, validate_sordina_document

# Rutas principales relativas al repositorio `PFG - VSC/`
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "web" / "models" / "clinical-e5-small-33m"
SYNTHETIC_PATH = REPO_ROOT / "web" / "shared" / "synthetic_20.json"
LABEL_MAP_PATH = REPO_ROOT / "web" / "shared" / "label_map.json"
OUT_DIR = REPO_ROOT / "python" / "out"

BANK_VERSION = "0.1.0-h1"


def strip_accents_nfc(text_nfc: str) -> str:
    """
    Elimina marcas diacríticas (tildes) de un texto ya normalizado en NFC.
    Mantiene la correspondencia 1-a-1 de índices para caracteres latinos españoles.
    """
    nfd = unicodedata.normalize("NFD", text_nfc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def sha256_text_nfc(text_nfc: str) -> str:
    """Calcula el SHA-256 hexadecimal sobre el texto normalizado NFC en UTF-8."""
    return hashlib.sha256(text_nfc.encode("utf-8")).hexdigest()


def softmax_rows(logits_2d: np.ndarray) -> np.ndarray:
    """
    Calcula softmax fila por fila de forma numéricamente estable
    (restando el máximo de cada fila antes de aplicar exp para evitar overflow).
    """
    shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def resolve_overlaps(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Regla operativa 2 de `sordina-spans/0.1`:
    Si dos spans se superponen, gana el más largo (en empate, mayor confianza y menor start).
    Devuelve la lista sin solapes ordenada por `start` ascendente.
    """
    if len(spans) <= 1:
        return sorted(spans, key=lambda s: (s["start"], s["end"]))

    # Ordenamos candidatos por longitud descendente, confianza descendente y start ascendente
    candidates = sorted(
        spans,
        key=lambda s: (-(s["end"] - s["start"]), -(s["confidence"] or 0.0), s["start"]),
    )
    accepted: list[dict[str, Any]] = []
    for cand in candidates:
        overlaps = any(
            not (cand["end"] <= acc["start"] or cand["start"] >= acc["end"])
            for acc in accepted
        )
        if not overlaps:
            accepted.append(cand)

    return sorted(accepted, key=lambda s: (s["start"], s["end"]))


def decode_bio_spans(
    logits_2d: np.ndarray,
    offsets: list[tuple[int, int]],
    id2label: dict[str, str],
    label_to_class: dict[str, str],
) -> list[dict[str, Any]]:
    """
    Convierte la matriz `logits` [seq_len, num_labels] + `offsets` en la lista
    de spans conformes a `sordina-spans/0.1` (sin texto original).
    """
    probs = softmax_rows(logits_2d)
    pred_ids = np.argmax(logits_2d, axis=-1)

    raw_entities: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for idx, (char_start, char_end) in enumerate(offsets):
        # Omitimos tokens especiales ([CLS], [SEP], padding) cuyo intervalo es vacío (0, 0)
        if char_end <= char_start:
            if current is not None:
                raw_entities.append(current)
                current = None
            continue

        pred_id = int(pred_ids[idx])
        tag = id2label[str(pred_id)]
        conf = float(probs[idx, pred_id])

        if tag == "O":
            if current is not None:
                raw_entities.append(current)
                current = None
            continue

        # Separamos prefijo BIO ('B' o 'I') y nombre fino de la entidad (ej. 'FIRSTNAME')
        if "-" in tag:
            prefix, label = tag.split("-", 1)
        else:
            prefix, label = "B", tag

        if prefix == "B":
            # Si el token actual es continuación directa sin espacio (subpalabra WordPiece)
            # de una entidad abierta con la MISMA etiqueta, lo fusionamos en el mismo span.
            if current is not None and current["label"] == label and char_start == current["end"]:
                current["end"] = int(char_end)
                current["scores"].append(conf)
            else:
                if current is not None:
                    raw_entities.append(current)
                current = {
                    "start": int(char_start),
                    "end": int(char_end),
                    "label": label,
                    "scores": [conf],
                }
        else:  # prefix == "I"
            if current is not None and current["label"] == label:
                current["end"] = int(char_end)
                current["scores"].append(conf)
            else:
                # Etiqueta I- sin B- previa del mismo tipo: abrimos nueva entidad
                if current is not None:
                    raw_entities.append(current)
                current = {
                    "start": int(char_start),
                    "end": int(char_end),
                    "label": label,
                    "scores": [conf],
                }

    if current is not None:
        raw_entities.append(current)

    # Traducimos cada entidad al formato `sordina-spans/0.1`
    formatted: list[dict[str, Any]] = []
    for ent in raw_entities:
        label = ent["label"]
        if label not in label_to_class:
            raise KeyError(f"Etiqueta '{label}' no encontrada en label_map.json")
        mean_conf = float(np.mean(ent["scores"]))
        # Aseguramos el rango cerrado [0.0, 1.0] frente a redondeos de coma flotante
        mean_conf = round(min(1.0, max(0.0, mean_conf)), 6)
        formatted.append(
            {
                "id": "",  # Se asigna secuencialmente (s1, s2...) tras resolver solapes
                "start": ent["start"],
                "end": ent["end"],
                "entity_class": label_to_class[label],
                "entity_label": label,
                "detector": "ner",
                "confidence": mean_conf,
                "strategy": None,
                "replacement": None,
                "status": "proposed",
            }
        )

    cleaned = resolve_overlaps(formatted)
    for i, sp in enumerate(cleaned, start=1):
        sp["id"] = f"s{i}"
    return cleaned


def build_sordina_document(
    doc_id: str,
    text_nfc: str,
    spans: list[dict[str, Any]],
    producer: dict[str, Any],
) -> dict[str, Any]:
    """Construye el documento JSON completo conforme a `sordina-spans/0.1` (cero texto original)."""
    text_len = len(text_nfc)
    return {
        "schema_version": "sordina-spans/0.1",
        "doc_id": doc_id,
        "text_sha256": sha256_text_nfc(text_nfc),
        "text_length": text_len,
        "producer": producer,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "segmentation": [{"start": 0, "end": text_len}],
        "spans": spans,
    }


def compute_span_f1(
    ref_docs: list[dict[str, Any]],
    cand_docs: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Calcula Precision, Recall y F1 a nivel de span exacto `(start, end, entity_class)`
    tal como exige la Guía de trabajo (pág. 5 y 7).
    """
    tp = fp = fn = 0
    discrepant_docs: list[dict[str, Any]] = []

    for ref, cand in zip(ref_docs, cand_docs):
        assert ref["doc_id"] == cand["doc_id"]
        assert ref["text_sha256"] == cand["text_sha256"]

        ref_set = {(s["start"], s["end"], s["entity_class"]) for s in ref["spans"]}
        cand_set = {(s["start"], s["end"], s["entity_class"]) for s in cand["spans"]}

        doc_tp = len(ref_set & cand_set)
        doc_fp = len(cand_set - ref_set)
        doc_fn = len(ref_set - cand_set)
        tp += doc_tp
        fp += doc_fp
        fn += doc_fn

        if doc_fp > 0 or doc_fn > 0:
            discrepant_docs.append(
                {
                    "doc_id": ref["doc_id"],
                    "only_in_ref": sorted(list(ref_set - cand_set)),
                    "only_in_cand": sorted(list(cand_set - ref_set)),
                }
            )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 1.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "discrepant_docs_count": len(discrepant_docs),
        "discrepant_docs": discrepant_docs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((MODEL_DIR / "export_metadata.json").read_text(encoding="utf-8"))
    label_to_class = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))["label_to_class"]
    synthetic_docs = json.loads(SYNTHETIC_PATH.read_text(encoding="utf-8"))["documents"]

    model_id: str = meta["model_id"]
    model_sha256: str = meta["model_sha256"]
    input_names: list[str] = meta["input_names"]
    id2label: dict[str, str] = meta["id2label"]
    requires_strip_accents: bool = meta["requires_strip_accents"]

    print(f"[1/4] Cargando tokenizador local desde {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)

    print(f"[2/4] Cargando Banda 1 (PyTorch desde caché local) y Banda 2 (ONNX Runtime Python)")
    pt_model = AutoModelForTokenClassification.from_pretrained(model_id, local_files_only=True)
    pt_model.eval()
    ort_session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])

    producer_band1 = {
        "component": "pfg2-server",
        "version": BANK_VERSION,
        "model_id": model_id,
        "model_sha256": None,  # En PyTorch original no se carga un .onnx
        "quantization": "fp32",
        "runtime": "python",
        "runtime_version": f"torch-{torch.__version__}",
    }
    producer_band2 = {
        "component": "pfg2-server",
        "version": BANK_VERSION,
        "model_id": model_id,
        "model_sha256": model_sha256,
        "quantization": "fp32",
        "runtime": "onnxruntime-python",
        "runtime_version": ort.__version__,
    }

    band1_outputs: list[dict[str, Any]] = []
    band2_outputs: list[dict[str, Any]] = []
    max_logit_diff_all = 0.0
    t_start = time.perf_counter()

    print(f"[3/4] Ejecutando inferencia sobre {len(synthetic_docs)} textos sintéticos...")
    for item in synthetic_docs:
        doc_id = item["doc_id"]
        text_nfc = unicodedata.normalize("NFC", item["text"])
        model_text = strip_accents_nfc(text_nfc) if requires_strip_accents else text_nfc

        # Verificamos invariante crítica: quitar tildes no altera la longitud en puntos de código
        assert len(model_text) == len(text_nfc), (
            f"Desajuste de longitud tras quitar tildes en {doc_id}: {len(model_text)} != {len(text_nfc)}"
        )

        encoded = tokenizer(
            model_text,
            return_offsets_mapping=True,
            return_tensors="np",
            truncation=True,
            max_length=512,
        )
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"][0].tolist()]

        # Banda 1: PyTorch
        pt_inputs = {name: torch.from_numpy(encoded[name]) for name in input_names}
        with torch.no_grad():
            pt_logits = pt_model(**pt_inputs).logits[0].cpu().numpy()

        # Banda 2: ONNX Runtime Python
        ort_inputs = {name: encoded[name].astype(np.int64) for name in input_names}
        ort_logits = ort_session.run(["logits"], ort_inputs)[0][0]

        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        if diff > max_logit_diff_all:
            max_logit_diff_all = diff

        spans_b1 = decode_bio_spans(pt_logits, offsets, id2label, label_to_class)
        spans_b2 = decode_bio_spans(ort_logits, offsets, id2label, label_to_class)

        band1_outputs.append(build_sordina_document(doc_id, text_nfc, spans_b1, producer_band1))
        band2_outputs.append(build_sordina_document(doc_id, text_nfc, spans_b2, producer_band2))

    elapsed = time.perf_counter() - t_start

    # Validamos las 40 salidas (20 Banda 1 + 20 Banda 2) contra sordina-spans/0.1
    print("[4/4] Validando las 40 salidas contra sordina-spans/0.1 y comparando Banda 1 vs. Banda 2...")
    validator = load_validator()
    for label, docs in [("Banda 1 (PyTorch)", band1_outputs), ("Banda 2 (ORT Python)", band2_outputs)]:
        for doc in docs:
            errs = validate_sordina_document(doc, validator)
            if errs:
                raise RuntimeError(f"Error de esquema en {label} ({doc['doc_id']}): {errs}")

    metrics = compute_span_f1(band1_outputs, band2_outputs)
    total_spans_b1 = sum(len(d["spans"]) for d in band1_outputs)
    total_spans_b2 = sum(len(d["spans"]) for d in band2_outputs)

    # Guardamos los JSON sin texto original
    b1_path = OUT_DIR / "h1_band1_pytorch.json"
    b2_path = OUT_DIR / "h1_band2_ort_python.json"
    rep_path = OUT_DIR / "h1_band1_vs_band2_report.json"

    b1_path.write_text(json.dumps(band1_outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    b2_path.write_text(json.dumps(band2_outputs, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "model_id": model_id,
        "model_sha256": model_sha256,
        "quantization": "fp32",
        "num_documents": len(synthetic_docs),
        "total_spans_band1": total_spans_b1,
        "total_spans_band2": total_spans_b2,
        "max_abs_diff_logits_across_20_docs": max_logit_diff_all,
        "span_equivalence_band1_vs_band2": metrics,
        "passes_fp32_threshold_0_995": metrics["f1"] >= 0.995,
        "elapsed_seconds": round(elapsed, 3),
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESUMEN PASO 3 (BANDAS 1 Y 2 EN PYTHON) ===")
    print(f"Documentos procesados:     {len(synthetic_docs)} (40/40 válidos contra sordina-spans/0.1)")
    print(f"Total spans detectados:    Banda 1 = {total_spans_b1} | Banda 2 = {total_spans_b2}")
    print(f"Error máx. en logits:      {max_logit_diff_all:.6e}")
    print(f"F1 span exacto (B1 vs B2): {metrics['f1']:.6f} (umbral fp32 >= 0.995 -> {'PASA' if report['passes_fp32_threshold_0_995'] else 'FALLA'})")
    print(f"Documentos discrepantes:   {metrics['discrepant_docs_count']}")
    print(f"Salidas guardadas en:      {OUT_DIR}")


if __name__ == "__main__":
    main()
