# Banco de desidentificación en el navegador (SORDINA / PFG 2)

Repositorio de trabajo del **PFG 2** dentro del ecosistema **SORDINA / CHORUS**, orientado a evaluar con mediciones objetivas la viabilidad de ejecutar desidentificación de texto en el navegador (sobre WebAssembly y ONNX Runtime Web en CPU) sin que el texto original salga hacia un servidor.

> **Privacidad y alcance:** Todas las pruebas se realizan exclusivamente con textos sintéticos o públicos (nunca datos reales). Ni las salidas `sordina-spans/0.1`, ni los *logs*, ni los registros de medición guardan el texto original.

---

## Estado actual: Hito 1 (H1) completado ✅

- **Hito 0 (Arranque):**
  - Servidor local aislado en `web/server.mjs` con cabeceras **COOP**, **COEP**, **CORP** y **CSP** (`connect-src 'self'`), verificado en navegador (`crossOriginIsolated: true`, `SharedArrayBuffer` disponible).
  - Escalera de 4 modelos NER abiertos en español seleccionada (`33,2M → 65,2M → ~125M → 568M` parámetros, licencias `Apache-2.0` y `MIT`), esquema `sordina-spans/0.1` y umbrales cerrados.
- **Hito 1 (Primer modelo en el navegador):**
  - Exportado `OpenMed/OpenMed-PII-Spanish-ClinicalE5-Small-33M-v1` (`33,2M` parámetros, `fp32`, `127,07 MiB`, `model_sha256`: `9000efc1...`) a ONNX mediante `python/export_model.py`.
  - Inferencia 100 % local en navegador dentro de un **Web Worker** (`web/worker.js`) con **ONNX Runtime Web v1.31.1** (WebAssembly CPU multihilo) y tokenizador local `@huggingface/transformers v3.8.1`, sin peticiones externas.
  - Emisión validada contra `sordina-spans/0.1` (`60/60` documentos válidos en las 3 bandas, incluyendo fixture de emojis `syn-0020` en puntos de código Unicode NFC).
  - **Equivalencia oficial a tres bandas (20 textos sintéticos):** **`F1 = 1,000000`** entre PyTorch, ONNX Runtime Python y navegador (`49/49` spans exactos, `0` discrepancias, diferencia máxima en `confidence = 0,000001`).
  - Latencia observada en Clase A (`4 hilos` Wasm): `1,27 s` de carga local, `498 ms` para el lote completo de 20 textos (~`25 ms`/texto) y pico de bloqueo del hilo principal de `8,06 ms`.

---

## Estructura del repositorio

```text
PFG - VSC/
├── .gitignore
├── README.md
├── python/
│   ├── requirements.txt                # Dependencias Python (entorno aislado .venv)
│   ├── export_model.py                 # Descarga, exportación ONNX (fp32), verificación y SHA-256
│   ├── validate_schema.py              # Validador estructural + semántico de sordina-spans/0.1
│   ├── run_reference.py                # Referencia Python: Banda 1 (PyTorch) y Banda 2 (ORT Python)
│   ├── compare_h1.py                   # Comparación oficial a 3 bandas (B1 vs B2 vs B3 Navegador)
│   └── schema/
│       └── sordina-spans-0.1.json      # JSON Schema Draft 2020-12 de sordina-spans/0.1
└── web/
    ├── package.json                    # Dependencias web locales (onnxruntime-web, transformers.js)
    ├── scripts/copy_vendor.mjs         # Copia binarios .mjs/.wasm a web/vendor/ (ignorado en Git)
    ├── shared/
    │   ├── label_map.json              # Mapeo 54 etiquetas OpenMed (+ CoNLL) -> 9 clases SORDINA
    │   └── synthetic_20.json           # 20 textos clínicos 100 % sintéticos (incl. emojis)
    ├── server.mjs                      # Servidor local aislado (127.0.0.1:8080, COOP/COEP/CORP/CSP)
    ├── index.html                      # Interfaz de prueba y lote H1
    ├── app.js                          # Hilo principal: latido UI, control del Worker y descarga JSON
    ├── worker.js                       # Web Worker: carga local e inferencia ORT Web (Wasm CPU)
    └── postprocess.js                  # Normalización NFC/tildes, offsets Unicode, BIO y sordina-spans/0.1
```

---

## Cómo reproducir el pipeline completo (H0 + H1)

Desde la raíz del repositorio (`PFG - VSC/`):

```powershell
# 1. Preparar entorno Python y exportar el modelo pequeño a web/models/ (1.ª vez, requiere internet)
python -m venv .\python\.venv
.\python\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch -r .\python\requirements.txt
.\python\.venv\Scripts\python.exe .\python\export_model.py

# 2. Validar el esquema sordina-spans/0.1 y generar referencia en Python (Bandas 1 y 2, offline)
.\python\.venv\Scripts\python.exe .\python\validate_schema.py
.\python\.venv\Scripts\python.exe .\python\run_reference.py

# 3. Instalar librerías web en local y copiar binarios a web/vendor/ (1.ª vez, requiere internet)
Set-Location .\web; npm install; npm run prepare-vendor; Set-Location ..

# 4. Arrancar el servidor aislado y abrir http://127.0.0.1:8080
node .\web\server.mjs
```

En el navegador (`http://127.0.0.1:8080`): cargar el modelo en el Web Worker, ejecutar el lote de 20 textos, descargar `h1_band3_browser.json` en `python/out/` y ejecutar la verificación a 3 bandas:

```powershell
.\python\.venv\Scripts\python.exe .\python\compare_h1.py
```
