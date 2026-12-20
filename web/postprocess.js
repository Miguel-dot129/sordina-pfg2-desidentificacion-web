/**
 * postprocess.js — Paso 5 de Hito 1 (PFG 2 / SORDINA)
 * ===================================================
 * Módulo ES puro (funciona tanto en el navegador / Web Worker como en Node.js)
 * que replica exactamente el preprocesado y postprocesado de `python/run_reference.py`:
 *
 *   1. Normalización Unicode NFC y eliminación de tildes (`stripAccentsNFC`)
 *      manteniendo índices 1-a-1 en puntos de código Unicode.
 *   2. Alineación determinista de offsets WordPiece en puntos de código Unicode
 *      (resolviendo el desfase UTF-16 de JavaScript con emojis / caracteres fuera del plano básico).
 *   3. `softmax` numéricamente estable, `argmax` y decodificación BIO + subpalabras.
 *   4. Mapeo `entity_label -> entity_class` usando `/shared/label_map.json`.
 *   5. Resolución de solapes (gana el span más largo) y construcción del JSON `sordina-spans/0.1`
 *      con `text_sha256` vía Web Crypto API (`crypto.subtle.digest('SHA-256', ...)`),
 *      cumpliendo la invariante de privacidad (cero texto original en la salida).
 */

/**
 * Normaliza un texto a Unicode NFC.
 * @param {string} text
 * @returns {string}
 */
export function normalizeNFC(text) {
  return text.normalize('NFC');
}

/**
 * Elimina marcas diacríticas (tildes) de un texto ya en NFC, preservando
 * la longitud carácter a carácter para modelos OpenMed entrenados sin tildes.
 * Equivale exactamente a `strip_accents_nfc` en Python.
 * @param {string} textNFC
 * @returns {string}
 */
export function stripAccentsNFC(textNFC) {
  // NFD separa cada letra acentuada en letra base + marca combinable (\p{Mn})
  return textNFC
    .normalize('NFD')
    .replace(/\p{Mn}/gu, '')
    .normalize('NFC');
}

/**
 * Calcula el SHA-256 en hexadecimal (64 chars minúscula) del texto NFC en UTF-8
 * usando la API estándar del navegador `crypto.subtle.digest`.
 * @param {string} textNFC
 * @returns {Promise<string>}
 */
export async function sha256TextNFC(textNFC) {
  const bytes = new TextEncoder().encode(textNFC);
  const hashBuffer = await crypto.subtle.digest('SHA-256', bytes);
  const hashArray = Array.from(new Uint8Array(hashBuffer));
  return hashArray.map((b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Devuelve si un carácter (1 punto de código) es signo de puntuación según BertPreTokenizer.
 * @param {string} ch
 * @returns {boolean}
 */
function isBertPunctuation(ch) {
  const cp = ch.codePointAt(0);
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

/**
 * Divide un texto en pre-tokens con la misma regla que `BertPreTokenizer`,
 * devolviendo intervalos [start, end) en PUNTOS DE CÓDIGO Unicode (no en UTF-16).
 * @param {string} modelText
 * @returns {Array<{start: number, end: number, text: string}>}
 */
function bertPreTokenizeCodePoints(modelText) {
  // Array.from() itera por puntos de código Unicode: un emoji ocupa exactamente 1 posición
  const cps = Array.from(modelText);
  const preTokens = [];
  let i = 0;

  while (i < cps.length) {
    const ch = cps[i];
    // Saltar espacios en blanco
    if (/\s/u.test(ch)) {
      i += 1;
      continue;
    }
    // Cada signo de puntuación forma su propio pre-token de longitud 1
    if (isBertPunctuation(ch)) {
      preTokens.push({ start: i, end: i + 1, text: ch.toLowerCase() });
      i += 1;
      continue;
    }
    // Acumular caracteres de palabra hasta el siguiente espacio o puntuación
    const start = i;
    while (i < cps.length && !/\s/u.test(cps[i]) && !isBertPunctuation(cps[i])) {
      i += 1;
    }
    preTokens.push({
      start,
      end: i,
      text: cps.slice(start, i).join('').toLowerCase(),
    });
  }

  return preTokens;
}

const SPECIAL_TOKENS = new Set(['[CLS]', '[SEP]', '[PAD]', '[MASK]', '<s>', '</s>', '<pad>']);

/**
 * Alinea la lista de tokens WordPiece con sus intervalos [start, end) en puntos de código
 * Unicode sobre `modelText`. Equivale al `offset_mapping` de Python.
 * @param {string} modelText
 * @param {string[]} tokens
 * @returns {Array<[number, number]>}
 */
export function alignWordPieceOffsets(modelText, tokens) {
  const preTokens = bertPreTokenizeCodePoints(modelText);
  const offsets = [];
  let ptIdx = 0;
  let innerPos = 0;

  for (const tok of tokens) {
    if (SPECIAL_TOKENS.has(tok)) {
      offsets.push([0, 0]);
      continue;
    }

    if (ptIdx >= preTokens.length) {
      offsets.push([0, 0]);
      continue;
    }

    // Si llega un token nuevo (sin prefijo ##) y ya estábamos en medio de un pre-token, avanzamos
    const isSubword = tok.startsWith('##');
    if (!isSubword && innerPos > 0) {
      ptIdx += 1;
      innerPos = 0;
    }

    if (ptIdx >= preTokens.length) {
      offsets.push([0, 0]);
      continue;
    }

    const pt = preTokens[ptIdx];
    const ptLen = pt.end - pt.start;

    if (tok === '[UNK]') {
      // En WordPiece, un [UNK] cubre el pre-token completo (p. ej. un emoji completo)
      offsets.push([pt.start, pt.end]);
      ptIdx += 1;
      innerPos = 0;
      continue;
    }

    const piece = isSubword ? tok.slice(2) : tok;
    const pieceLen = Array.from(piece).length;
    const start = pt.start + innerPos;
    const end = Math.min(pt.end, start + pieceLen);
    offsets.push([start, end]);

    innerPos += pieceLen;
    if (innerPos >= ptLen) {
      ptIdx += 1;
      innerPos = 0;
    }
  }

  return offsets;
}

/**
 * Regla operativa 2 de `sordina-spans/0.1`:
 * Si dos spans se superponen, gana el más largo (en empate, mayor confianza y menor start).
 * @param {Array<object>} spans
 * @returns {Array<object>}
 */
export function resolveOverlaps(spans) {
  if (spans.length <= 1) {
    return [...spans].sort((a, b) => a.start - b.start || a.end - b.end);
  }

  const candidates = [...spans].sort((a, b) => {
    const lenDiff = (b.end - b.start) - (a.end - a.start);
    if (lenDiff !== 0) return lenDiff;
    const confDiff = (b.confidence ?? 0) - (a.confidence ?? 0);
    if (confDiff !== 0) return confDiff;
    return a.start - b.start;
  });

  const accepted = [];
  for (const cand of candidates) {
    const overlaps = accepted.some((acc) => !(cand.end <= acc.start || cand.start >= acc.end));
    if (!overlaps) {
      accepted.push(cand);
    }
  }

  return accepted.sort((a, b) => a.start - b.start || a.end - b.end);
}

/**
 * Decodifica el array plano de logits [seqLen * numLabels] + offsets en puntos de código
 * a la lista de spans conformes a `sordina-spans/0.1`.
 * Réplica exacta de `decode_bio_spans` en `python/run_reference.py`.
 *
 * @param {Float32Array|number[]} logitsFlat
 * @param {number} seqLen
 * @param {number} numLabels
 * @param {Array<[number, number]>} offsets
 * @param {Record<string, string>} id2label
 * @param {Record<string, string>} labelToClass
 * @returns {Array<object>}
 */
export function decodeBioSpans(logitsFlat, seqLen, numLabels, offsets, id2label, labelToClass) {
  const rawEntities = [];
  let current = null;

  for (let idx = 0; idx < seqLen; idx += 1) {
    const [charStart, charEnd] = offsets[idx] || [0, 0];

    // Omitimos tokens especiales ([CLS], [SEP], padding) con intervalo vacío
    if (charEnd <= charStart) {
      if (current !== null) {
        rawEntities.push(current);
        current = null;
      }
      continue;
    }

    // 1. argmax y valor máximo de la fila para softmax estable
    const rowOffset = idx * numLabels;
    let maxVal = -Infinity;
    let predId = 0;
    for (let j = 0; j < numLabels; j += 1) {
      const v = logitsFlat[rowOffset + j];
      if (v > maxVal) {
        maxVal = v;
        predId = j;
      }
    }

    // 2. Softmax solo para obtener la probabilidad de la etiqueta ganadora
    let sumExp = 0;
    for (let j = 0; j < numLabels; j += 1) {
      sumExp += Math.exp(logitsFlat[rowOffset + j] - maxVal);
    }
    const conf = 1.0 / sumExp; // porque exp(maxVal - maxVal) === 1
    const tag = id2label[String(predId)];

    if (tag === 'O') {
      if (current !== null) {
        rawEntities.push(current);
        current = null;
      }
      continue;
    }

    const dashIdx = tag.indexOf('-');
    const prefix = dashIdx >= 0 ? tag.slice(0, dashIdx) : 'B';
    const label = dashIdx >= 0 ? tag.slice(dashIdx + 1) : tag;

    if (prefix === 'B') {
      // Fusión de subpalabras WordPiece contiguas con la misma etiqueta (sin espacio intermedio)
      if (current !== null && current.label === label && charStart === current.end) {
        current.end = charEnd;
        current.scores.push(conf);
      } else {
        if (current !== null) rawEntities.push(current);
        current = { start: charStart, end: charEnd, label, scores: [conf] };
      }
    } else {
      // Prefijo 'I'
      if (current !== null && current.label === label) {
        current.end = charEnd;
        current.scores.push(conf);
      } else {
        if (current !== null) rawEntities.push(current);
        current = { start: charStart, end: charEnd, label, scores: [conf] };
      }
    }
  }

  if (current !== null) {
    rawEntities.push(current);
  }

  const formatted = rawEntities.map((ent) => {
    const entityClass = labelToClass[ent.label];
    if (!entityClass) {
      throw new Error(`Etiqueta '${ent.label}' no encontrada en label_map.json`);
    }
    const sum = ent.scores.reduce((acc, v) => acc + v, 0);
    const meanConf = Math.min(1.0, Math.max(0.0, sum / ent.scores.length));
    return {
      id: '',
      start: ent.start,
      end: ent.end,
      entity_class: entityClass,
      entity_label: ent.label,
      detector: 'ner',
      confidence: Number(meanConf.toFixed(6)),
      strategy: null,
      replacement: null,
      status: 'proposed',
    };
  });

  const cleaned = resolveOverlaps(formatted);
  cleaned.forEach((sp, i) => {
    sp.id = `s${i + 1}`;
  });
  return cleaned;
}

/**
 * Construye el documento JSON completo `sordina-spans/0.1` (sin texto original).
 * @param {object} params
 * @returns {Promise<object>}
 */
export async function buildSordinaDocument({ docId, textNFC, spans, producer }) {
  // Longitud en PUNTOS DE CÓDIGO Unicode (no en unidades UTF-16 de .length)
  const textLength = Array.from(textNFC).length;
  const textSha256 = await sha256TextNFC(textNFC);
  const createdAt = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');

  return {
    schema_version: 'sordina-spans/0.1',
    doc_id: docId,
    text_sha256: textSha256,
    text_length: textLength,
    producer,
    created_at: createdAt,
    segmentation: [{ start: 0, end: textLength }],
    spans,
  };
}
