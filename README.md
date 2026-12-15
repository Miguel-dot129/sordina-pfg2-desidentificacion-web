# Banco de desidentificación en el navegador (SORDINA / PFG 2)

Repositorio de trabajo del **PFG 2** dentro del ecosistema **SORDINA / CHORUS**, orientado a evaluar con mediciones objetivas la viabilidad de ejecutar desidentificación de texto en el navegador (sobre WebAssembly y ONNX Runtime Web en CPU) sin que el texto original salga hacia un servidor.

> **Privacidad y alcance:** Todas las pruebas se realizan exclusivamente con textos sintéticos o públicos (nunca datos reales). Ni las salidas, ni los *logs*, ni los registros de medición guardan el texto original.

---

## Estado actual: Hito 0 (H0)

- **Servidor local y aislamiento de origen:** Configurado en `web/server.mjs` con cabeceras de seguridad y aislamiento (**COOP**, **COEP** y **CSP** con `connect-src` restringido al origen), verificado en navegador (`crossOriginIsolated: true` y `SharedArrayBuffer` disponible).
- **Documentación elaborada en local (pendiente de revisión con el tutor):**
  - Selección inicial de 4 modelos NER candidatos en español con licencia abierta y viabilidad de exportación.
  - Inventario de equipos de prueba (Clases A–D, con Clase A registrada y datos del segundo equipo y móvil en revisión).
  - Cierre de esquema (`sordina-spans/0.1`), privacidad y umbrales de equivalencia/viabilidad.
  - Lectura dirigida base (ONNX Runtime Web, WebAssembly, Transformers.js y MEDDOCAN).
- **Pendiente para la reunión de seguimiento:** Confirmar acceso al repositorio compartido y a **BANCO** (sin subir nunca datos de BANCO al repositorio), y completar los datos restantes del inventario antes de avanzar con **H1**.

---

## Estructura actual del proyecto

```text
PFG - VSC/
├── README.md
├── python/        # Carpeta de apoyo/pruebas en Python
└── web/
    ├── server.mjs   # Servidor local con cabeceras COOP, COEP y CSP
    ├── index.html   # Página de prueba para comprobar aislamiento en navegador
    └── app.js       # Script de cliente / comprobación en navegador
```

## Servidor de desarrollo y cómo arrancarlo

El archivo `web/server.mjs` levanta un servidor HTTP local para servir los archivos estáticos de `web/` añadiendo las cabeceras necesarias para el aislamiento de origen (`crossOriginIsolated`), requisito previo para el uso de `SharedArrayBuffer` y WebAssembly multihilo en el navegador:

- **`Cross-Origin-Opener-Policy` (COOP):** aísla el contexto de navegación frente a ventanas de otros orígenes.
- **`Cross-Origin-Embedder-Policy` (COEP):** exige que los recursos cargados de forma cruzada declaren permiso explícito, habilitando `SharedArrayBuffer`.
- **`Content-Security-Policy` (CSP):** restringe el origen de conexiones/recursos (como `connect-src` al propio origen) para reforzar el control de red durante las pruebas.

### Pasos para ejecutarlo

1. Abre una terminal en la carpeta `web/` (o en la raíz del proyecto según cómo esté configurado tu script).
2. Arranca el servidor con Node.js:

```bash
node server.mjs
```

3. Abre la dirección local indicada en la consola (por ejemplo, `http://localhost:3000` o el puerto configurado en `server.mjs`) y comprueba en la consola del navegador que `crossOriginIsolated` es `true`.
