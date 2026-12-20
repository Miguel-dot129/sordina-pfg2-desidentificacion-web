"""
compare_h1.py — Paso 6 de Hito 1 (PFG 2 / SORDINA)
==================================================
Valida las 20 salidas generadas por el navegador (`python/out/h1_band3_browser.json`)
contra el contrato `sordina-spans/0.1` y realiza la comparación oficial a **tres bandas**:

  - Banda 1: PyTorch original en Python          (`python/out/h1_band1_pytorch.json`)
  - Banda 2: ONNX Runtime en Python              (`python/out/h1_band2_ort_python.json`)
  - Banda 3: ONNX Runtime Web en el navegador    (`python/out/h1_band3_browser.json`)

Verifica además:
  - Coincidencia exacta de `text_sha256` y `text_length` (puntos de código Unicode) en los 20 textos,
    prestando atención especial al fixture con emojis (`syn-0020`).
  - Cumplimiento del umbral de entrada `fp32`: F1 >= 0,995 por span exacto `(start, end, entity_class)`.
  - Ausencia de texto original en las salidas JSON (invariante de privacidad).

Uso (desde `PFG - VSC/`):
    python/.venv/Scripts/python.exe python/compare_h1.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from run_reference import compute_span_f1
from validate_schema import load_validator, validate_sordina_document

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "python" / "out"

DEFAULT_BAND1 = OUT_DIR / "h1_band1_pytorch.json"
DEFAULT_BAND2 = OUT_DIR / "h1_band2_ort_python.json"
DEFAULT_BAND3 = OUT_DIR / "h1_band3_browser.json"
DEFAULT_REPORT = OUT_DIR / "h1_three_way_report.json"


def validate_band(name: str, docs: list[dict[str, Any]], validator: Any) -> None:
    """Valida todos los documentos de una banda contra `sordina-spans/0.1`."""
    for doc in docs:
        errs = validate_sordina_document(doc, validator)
        if errs:
            raise RuntimeError(f"Error de esquema en {name} ({doc.get('doc_id', '?')}): {errs}")


def check_max_confidence_diff(ref_docs: list[dict[str, Any]], cand_docs: list[dict[str, Any]]) -> float:
    """Calcula la diferencia máxima en el campo `confidence` entre spans emparejados."""
    max_diff = 0.0
    for r, c in zip(ref_docs, cand_docs):
        r_map = {(s["start"], s["end"], s["entity_class"]): s["confidence"] for s in r["spans"]}
        for s in c["spans"]:
            key = (s["start"], s["end"], s["entity_class"])
            if key in r_map and r_map[key] is not None and s["confidence"] is not None:
                diff = abs(float(r_map[key]) - float(s["confidence"]))
                if diff > max_diff:
                    max_diff = diff
    return max_diff


def main() -> int:
    parser = argparse.ArgumentParser(description="Comparación a 3 bandas de Hito 1 (Python vs. Navegador).")
    parser.add_argument("--band1", type=Path, default=DEFAULT_BAND1)
    parser.add_argument("--band2", type=Path, default=DEFAULT_BAND2)
    parser.add_argument("--band3", type=Path, default=DEFAULT_BAND3)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    for label, p in [("Banda 1 (PyTorch)", args.band1), ("Banda 2 (ORT Python)", args.band2), ("Banda 3 (Navegador)", args.band3)]:
        if not p.exists():
            print(f"[ERROR] No se encontró {label}: {p}")
            if p == args.band3:
                print("        Descarga `h1_band3_browser.json` desde http://127.0.0.1:8080 y guárdalo en python/out/.")
            return 1

    b1 = json.loads(args.band1.read_text(encoding="utf-8"))
    b2 = json.loads(args.band2.read_text(encoding="utf-8"))
    b3 = json.loads(args.band3.read_text(encoding="utf-8"))

    if not (len(b1) == len(b2) == len(b3)):
        print(f"[ERROR] Número distinto de documentos: B1={len(b1)}, B2={len(b2)}, B3={len(b3)}")
        return 1

    # 1. Validación estricta contra el esquema sordina-spans/0.1 en las 3 bandas
    validator = load_validator()
    validate_band("Banda 1 (PyTorch)", b1, validator)
    validate_band("Banda 2 (ORT Python)", b2, validator)
    validate_band("Banda 3 (Navegador)", b3, validator)
    print(f"[OK] Validación sordina-spans/0.1 superada en las 3 bandas ({len(b3)}/20 documentos cada una).")

    # 2. Verificación explícita de `text_sha256`, `text_length` y fixture de emojis (`syn-0020`)
    for d2, d3 in zip(b2, b3):
        assert d2["doc_id"] == d3["doc_id"], f"Orden de doc_id distinto: {d2['doc_id']} vs {d3['doc_id']}"
        assert d2["text_sha256"] == d3["text_sha256"], f"SHA-256 distinto en {d2['doc_id']}"
        assert d2["text_length"] == d3["text_length"], (
            f"text_length (puntos de código) distinto en {d2['doc_id']}: Python={d2['text_length']} vs JS={d3['text_length']}"
        )

    emoji_b2 = next(d for d in b2 if d["doc_id"] == "syn-0020")
    emoji_b3 = next(d for d in b3 if d["doc_id"] == "syn-0020")
    emoji_spans_b2 = [(s["start"], s["end"], s["entity_class"]) for s in emoji_b2["spans"]]
    emoji_spans_b3 = [(s["start"], s["end"], s["entity_class"]) for s in emoji_b3["spans"]]
    emoji_exact_match = emoji_spans_b2 == emoji_spans_b3

    # 3. Cálculo de F1 a nivel de span exacto entre las 3 bandas
    m_b1_b2 = compute_span_f1(b1, b2)
    m_b2_b3 = compute_span_f1(b2, b3)
    m_b1_b3 = compute_span_f1(b1, b3)
    max_conf_diff_b2_b3 = check_max_confidence_diff(b2, b3)

    passes_h1 = m_b1_b2["f1"] >= 0.995 and m_b2_b3["f1"] >= 0.995 and m_b1_b3["f1"] >= 0.995 and emoji_exact_match

    report = {
        "model_id": b3[0]["producer"]["model_id"],
        "model_sha256": b3[0]["producer"]["model_sha256"],
        "quantization": b3[0]["producer"]["quantization"],
        "browser_runtime": b3[0]["producer"]["runtime"],
        "browser_runtime_version": b3[0]["producer"]["runtime_version"],
        "num_documents": len(b3),
        "schema_validation_all_bands": "PASS",
        "emoji_fixture_syn_0020": {
            "text_length_code_points": emoji_b3["text_length"],
            "spans_count": len(emoji_spans_b3),
            "exact_match_python_vs_browser": emoji_exact_match,
        },
        "band1_pytorch_vs_band2_ort_python": m_b1_b2,
        "band2_ort_python_vs_band3_browser": m_b2_b3,
        "band1_pytorch_vs_band3_browser": m_b1_b3,
        "max_confidence_diff_b2_vs_b3": round(max_conf_diff_b2_b3, 6),
        "passes_fp32_threshold_0_995": passes_h1,
    }

    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== INFORME OFICIAL A TRES BANDAS (HITO 1) ===")
    print(f"Modelo:                        {report['model_id']} ({report['quantization']})")
    print(f"Runtime navegador:             {report['browser_runtime']} v{report['browser_runtime_version']}")
    print(f"F1 Banda 1 vs Banda 2:         {m_b1_b2['f1']:.6f} (discrepancias: {m_b1_b2['discrepant_docs_count']})")
    print(f"F1 Banda 2 vs Banda 3 (JS):    {m_b2_b3['f1']:.6f} (discrepancias: {m_b2_b3['discrepant_docs_count']})")
    print(f"F1 Banda 1 vs Banda 3 (JS):    {m_b1_b3['f1']:.6f} (discrepancias: {m_b1_b3['discrepant_docs_count']})")
    print(f"Dif. máx. en confidence B2-B3: {max_conf_diff_b2_b3:.6f}")
    print(f"Fixture emojis (syn-0020):     {'OK (exacto)' if emoji_exact_match else 'FALLO'} ({len(emoji_spans_b3)} spans, len={emoji_b3['text_length']})")
    print(f"Veredicto H1 (fp32 >= 0.995):  {'SUPERADO (PASA)' if passes_h1 else 'NO SUPERADO'}")
    print(f"Informe guardado en:           {args.report}")
    return 0 if passes_h1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
