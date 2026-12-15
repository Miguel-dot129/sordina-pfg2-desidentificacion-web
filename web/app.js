// Busca en el HTML el elemento donde mostraremos el estado del entorno
const statusEl = document.getElementById('status');
if (statusEl) {
  // Comprueba si el contexto está aislado (requerido para SharedArrayBuffer / multihilo)
  const isolated = window.crossOriginIsolated;
  // Comprueba si el constructor SharedArrayBuffer existe en el navegador
  const sab = typeof SharedArrayBuffer !== 'undefined';
  // Escribe el resultado en el párrafo de estado de la página
  statusEl.textContent = `crossOriginIsolated: ${isolated} | SharedArrayBuffer disponible: ${sab}`;
}