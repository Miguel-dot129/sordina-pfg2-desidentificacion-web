"""
export_model.py — Paso 1 de Hito 1 (PFG 2 / SORDINA)
====================================================
Descarga un modelo NER/PII abierto de Hugging Face, lo exporta a formato ONNX (fp32),
copia los archivos del tokenizador en local, verifica que la salida de ONNX Runtime
coincide con la de PyTorch y calcula el hash SHA-256 oficial (`model_sha256`).

Uso básico (desde la carpeta `PFG - VSC/`):
    python/.venv/Scripts/python.exe python/export_model.py

Regla de privacidad:
    La frase de prueba que se usa para trazar el grafo ONNX es 100 % sintética/inventada.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time
import unicodedata

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer


# Modelo pequeño elegido para arrancar Hito 1 (33,2M parámetros, licencia Apache-2.0)
DEFAULT_MODEL_ID = "OpenMed/OpenMed-PII-Spanish-ClinicalE5-Small-33M-v1"
# Carpeta de salida dentro de web/models/ (se servirá en local desde 127.0.0.1:8080 e irá en .gitignore)
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "models" / "clinical-e5-small-33m"
# Versión de opset ONNX: 14 es ampliamente compatible con ONNX Runtime Web (Wasm) y Transformers tipo BERT/RoBERTa
DEFAULT_OPSET = 14


def strip_accents_nfc(text: str) -> str:
    """
    Normaliza a Unicode NFC y elimina marcas diacríticas (tildes) preservando
    la longitud carácter a carácter para modelos OpenMed entrenados sin tildes.
    """
    nfc = unicodedata.normalize("NFC", text)
    nfd = unicodedata.normalize("NFD", nfc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def compute_sha256(file_path: Path) -> str:
    """Calcula el hash SHA-256 en hexadecimal leyendo el archivo por bloques (sin cargar todo en RAM)."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_to_onnx(model_id: str, out_dir: Path, opset: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    print(f"[1/6] Cargando configuración, tokenizador y modelo PyTorch desde Hugging Face: {model_id}")
    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(model_id)
    # Ponemos el modelo en modo evaluación (desactiva dropout para que la salida sea determinista)
    model.eval()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"      Arquitectura (model_type): {config.model_type} | Parámetros exactos: {num_params:,} | Etiquetas: {config.num_labels}")
    print(f"      Descarga/carga completada en {time.perf_counter() - t0:.2f} s")

    # Guardamos en local el tokenizador y config.json para que el navegador los cargue sin internet
    print(f"[2/6] Guardando tokenizador y config.json en {out_dir}")
    tokenizer.save_pretrained(out_dir)
    config.save_pretrained(out_dir)

    # Preparamos una frase 100 % sintética solo para trazar la forma de los tensores en el grafo ONNX
    sample_text = strip_accents_nfc("Paciente Maria Lopez, DNI 12345678Z, acudio a consulta en Madrid el 10/05/2025.")
    encoded = tokenizer(sample_text, return_tensors="pt")

    # Filtramos solo las entradas que realmente acepta el método forward() del modelo
    forward_params = set(inspect.signature(model.forward).parameters.keys())
    input_names = [k for k in encoded.keys() if k in forward_params]
    dummy_inputs = tuple(encoded[k] for k in input_names)

    # Declaramos ejes dinámicos: así el archivo .onnx aceptará cualquier batch_size y cualquier longitud de frase
    dynamic_axes = {name: {0: "batch_size", 1: "sequence_length"} for name in input_names}
    dynamic_axes["logits"] = {0: "batch_size", 1: "sequence_length"}

    print(f"[3/6] Exportando grafo ONNX (fp32, opset={opset}) con entradas={input_names} -> {onnx_path}")
    t_exp = time.perf_counter()

    # Usamos un pequeño envoltorio para que el modelo devuelva únicamente el tensor `logits`
    class LogitsOnlyWrapper(torch.nn.Module):
        def __init__(self, inner_model: torch.nn.Module, names: list[str]) -> None:
            super().__init__()
            self.inner = inner_model
            self.names = names

        def forward(self, *args: torch.Tensor) -> torch.Tensor:
            kwargs = dict(zip(self.names, args))
            return self.inner(**kwargs).logits

    wrapper = LogitsOnlyWrapper(model, input_names)
    wrapper.eval()

    # En PyTorch 2.6+ pasamos dynamo=False para usar el exportador clásico TorchScript,
    # muy estable y 100 % compatible con ONNX Runtime Web (WebAssembly).
    export_kwargs = dict(
        f=str(onnx_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, dummy_inputs, **export_kwargs)

    print(f"      Exportación finalizada en {time.perf_counter() - t_exp:.2f} s")

    # Comprobamos que el grafo ONNX es estructuralmente válido
    print("[4/6] Validando estructura del archivo ONNX con onnx.checker...")
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("      Validación estructural OK.")

    # Verificación rápida numérica: comparamos logits de PyTorch frente a ONNX Runtime en Python
    print("[5/6] Verificando equivalencia numérica (PyTorch vs. ONNX Runtime Python)...")
    with torch.no_grad():
        pt_logits = wrapper(*dummy_inputs).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {name: encoded[name].cpu().numpy() for name in input_names}
    ort_logits = session.run(["logits"], ort_inputs)[0]

    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pt_preds = np.argmax(pt_logits, axis=-1)
    ort_preds = np.argmax(ort_logits, axis=-1)
    exact_token_match = bool(np.array_equal(pt_preds, ort_preds))
    print(f"      Diferencia máxima absoluta en logits: {max_abs_diff:.6e}")
    print(f"      Coincidencia exacta de argmax por token: {exact_token_match}")

    # Calculamos el hash SHA-256 del .onnx (campo obligatorio `model_sha256` en sordina-spans/0.1)
    print("[6/6] Calculando model_sha256 y guardando metadatos de exportación...")
    model_sha256 = compute_sha256(onnx_path)
    file_sizes = {
        p.name: p.stat().st_size
        for p in sorted(out_dir.iterdir())
        if p.is_file()
    }
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)

    metadata = {
        "model_id": model_id,
        "model_type": config.model_type,
        "num_parameters": num_params,
        "num_labels": int(config.num_labels),
        "quantization": "fp32",
        "opset_version": opset,
        "onnx_file": onnx_path.name,
        "onnx_size_bytes": onnx_path.stat().st_size,
        "onnx_size_mb": round(onnx_mb, 2),
        "model_sha256": model_sha256,
        "input_names": input_names,
        "output_names": ["logits"],
        "requires_strip_accents": "openmed-pii-spanish" in model_id.lower(),
        "verification": {
            "max_abs_diff_logits": max_abs_diff,
            "exact_token_argmax_match": exact_token_match,
        },
        "versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "files_bytes": file_sizes,
        "id2label": {str(k): v for k, v in config.id2label.items()},
    }

    meta_path = out_dir / "export_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESUMEN DE EXPORTACIÓN ===")
    print(f"Modelo:       {model_id}")
    print(f"Archivo ONNX: {onnx_path} ({onnx_mb:.2f} MB)")
    print(f"model_sha256: {model_sha256}")
    print(f"Entradas:     {input_names}")
    print(f"Metadatos:    {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta un modelo NER de Hugging Face a ONNX (fp32).")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Identificador del modelo en Hugging Face")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directorio de salida local")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET, help="Versión de opset ONNX")
    args = parser.parse_args()
    export_to_onnx(args.model_id, args.out_dir, args.opset)


if __name__ == "__main__":
    main()
