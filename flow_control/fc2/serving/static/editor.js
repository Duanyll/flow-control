// Keep the request editable while Monaco and its JSON worker load.
const fallback = document.querySelector("#fallback");
const status = document.querySelector("#schemaStatus");
const base = "https://cdn.jsdelivr.net/npm/monaco-editor@0.52.2/min/";
let editor;

export const read = () => (editor ? editor.getValue() : fallback.value);
export function write(text) {
  if (editor) editor.setValue(text);
  else fallback.value = text;
}

export async function initEditor(submit) {
  status.textContent = "Loading editor…";
  try {
    const [schema] = await Promise.all([
      fetch("v1/fc2/schema").then((r) => r.json()),
      new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = base + "vs/loader.js";
        script.onerror = reject;
        script.onload = () => {
          window.require.config({ paths: { vs: base + "vs" } });
          window.require(["vs/editor/editor.main"], resolve, reject);
        };
        document.head.append(script);
      }),
    ]);
    const worker = `self.MonacoEnvironment={baseUrl:"${base}"};importScripts("${base}vs/base/worker/workerMain.js");`;
    const workerURL = URL.createObjectURL(new Blob([worker], { type: "text/javascript" }));
    window.MonacoEnvironment = { getWorkerUrl: () => workerURL };
    const uri = monaco.Uri.parse("inmemory://fc2/request.json");
    monaco.languages.json.jsonDefaults.setDiagnosticsOptions({
      validate: true,
      allowComments: false,
      enableSchemaRequest: false,
      schemas: [{ uri: new URL("v1/fc2/schema", location.href).href, fileMatch: [uri.toString()], schema }],
    });
    const model = monaco.editor.createModel(read(), "json", uri);
    editor = monaco.editor.create(document.querySelector("#editor"), {
      model,
      automaticLayout: true,
      minimap: { enabled: false },
      folding: false,
      scrollBeyondLastLine: false,
      lineNumbersMinChars: 3,
      glyphMargin: false,
      fontSize: 13,
      tabSize: 2,
      wordWrap: "on",
      padding: { top: 10, bottom: 10 },
      fixedOverflowWidgets: true,
      ariaLabel: "Request JSON",
    });
    fallback.hidden = true;
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, submit);
    status.textContent = "JSON Schema";
  } catch {
    status.textContent = "Plain text";
  }
}

// A contour drawing for the empty preview. No sample output is sent to the client.
export function landscape(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.scale(2, 2);
  const sun = ctx.createLinearGradient(0, 40, 0, 151);
  sun.addColorStop(0, "#ffab79");
  sun.addColorStop(1, "#ffdfbd");
  ctx.fillStyle = sun;
  ctx.beginPath();
  ctx.arc(245, 87, 53, 0, 2 * Math.PI);
  ctx.fill();
  const { sin, exp } = Math;
  for (let i = 0; i < 53; i++) {
    const z = i / 52;
    ctx.beginPath();
    for (let x = 0; x <= 450; x++) {
      const t = x / 450;
      const hill = (a, w) => exp(-(((t - a) / w) ** 2));
      const y =
        137 +
        z * 47 -
        (73 - 45 * z) * hill(0.35 - 0.17 * z, 0.15) -
        (46 + 8 * z) * hill(0.72 + 0.14 * z, 0.135) +
        9 * sin(10 * t + 7 * z) +
        3 * sin(42 * t + 4 * z);
      ctx.lineTo(x, y);
    }
    ctx.strokeStyle = `rgba(103,74,214,${0.4 + z * 0.49})`;
    ctx.lineWidth = 0.85;
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "destination-in";
  const fade = ctx.createRadialGradient(230, 110, 45, 230, 110, 220);
  fade.addColorStop(0, "#000");
  fade.addColorStop(0.55, "#000e");
  fade.addColorStop(1, "#0000");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 450, 200);
  const floor = ctx.createLinearGradient(0, 130, 0, 183);
  floor.addColorStop(0, "#000");
  floor.addColorStop(1, "#0000");
  ctx.fillStyle = floor;
  ctx.fillRect(0, 0, 450, 200);
  ctx.globalCompositeOperation = "source-over";
  for (const [x, y, s] of [
    [132, 40, 1],
    [151, 31, 0.73],
    [168, 41, 0.56],
  ]) {
    ctx.beginPath();
    ctx.moveTo(x - 8 * s, y - 2 * s);
    ctx.quadraticCurveTo(x - 3 * s, y - 2 * s, x, y + 2 * s);
    ctx.quadraticCurveTo(x + 3 * s, y - 3 * s, x + 8 * s, y - 4 * s);
    ctx.strokeStyle = "#7e70ae";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }
}
