import { read, write, initEditor, landscape } from "./editor.js";
import { $, element, button, json, modal, send } from "./requests.js";

let deployment,
  mode,
  quality,
  editorStarted = false;
const source = [],
  parts = new Map();
let mask,
  serial = 0;

const modes = {
  generations: ["v1/images/generations", "Generate"],
  edits: ["v1/images/edits", "Edit image"],
  native: ["v1/fc2/generate", "Send request"],
};
const has = (object) => Object.keys(object).length > 0;
const operation = () => (mode === "edits" && mask ? "inpaint" : mode);
function showError(message = "") {
  $("error").hidden = !message;
  $("error").textContent = message;
}
function options(select, values, preferred) {
  select.replaceChildren(...values.map((v) => new Option(v, v)));
  if (values.includes(preferred)) select.value = preferred;
}
function modelsFor(action) {
  return Object.keys(deployment.models).filter((name) => {
    const model = deployment.models[name];
    return has(model[action]) || (action === "edits" && has(model.inpaint));
  });
}

function updateQuality() {
  const model = deployment.models[$("model").value];
  $("mask").parentElement.hidden = !has(model.inpaint) && !mask;
  const routes = model[operation()];
  const keys = Object.keys(routes);
  quality = keys.includes(quality) ? quality : keys.includes("auto") ? "auto" : keys[0];
  $("qualities").replaceChildren();
  if (!keys.length) {
    $("qualities").textContent = mask ? "Remove the mask to use this model." : "This model requires a mask.";
  }
  $("submit").disabled = !keys.length;
  for (const name of keys) {
    const item = button(
      name,
      () => {
        quality = name;
        updateQuality();
      },
      "",
    );
    item.setAttribute("aria-pressed", name === quality);
    item.title = routes[name];
    $("qualities").append(item);
  }
}

function changeMode(action) {
  mode = action;
  showError();
  const native = mode === "native";
  for (const tab of document.querySelectorAll("[data-mode]")) {
    tab.setAttribute("aria-pressed", tab.dataset.mode === mode);
  }
  document.querySelector("main").classList.toggle("native", native);
  $("native").hidden = !native;
  $("images").hidden = native;
  $("editFiles").hidden = mode !== "edits";
  $("endpoint").textContent = "POST /" + modes[mode][0];
  $("submit").querySelector("span").textContent = modes[mode][1];
  $("submit").disabled = false;
  if (native) {
    if (!editorStarted) {
      loadRecipe();
      initEditor(() => $("composer").requestSubmit());
      editorStarted = true;
    }
  } else {
    options($("model"), modelsFor(mode), $("model").value || deployment.default_model);
    $("prompt").placeholder =
      mode === "edits" ? "Describe what to change…" : "Describe the image you want to create…";
    updateQuality();
  }
}

function files(target, entries) {
  for (const img of target.querySelectorAll("img")) URL.revokeObjectURL(img.src);
  target.replaceChildren();
  for (const [label, file, remove] of entries) {
    const chip = element("div", null, "file");
    const image = element("img");
    image.src = URL.createObjectURL(file);
    image.alt = chip.title = file.name;
    const close = button("×", remove, "icon");
    close.ariaLabel = "Remove " + label;
    chip.append(image, label, close);
    target.append(chip);
  }
}
function editFiles() {
  const entries = source.map((file, i) => [
    String(i + 1),
    file,
    () => {
      source.splice(i, 1);
      editFiles();
    },
  ]);
  if (mask)
    entries.push([
      "Mask",
      mask,
      () => {
        mask = null;
        editFiles();
      },
    ]);
  files($("sources"), entries);
  updateQuality();
}
$("source").onchange = (e) => {
  source.push(...e.target.files);
  e.target.value = "";
  editFiles();
};
$("mask").onchange = (e) => {
  mask = e.target.files[0];
  e.target.value = "";
  editFiles();
};

const imageFields = [
  "reference_images",
  "inpaint_image",
  "inpaint_mask",
  "control_image",
  "clean_image",
  "layer_images",
];
function loadRecipe() {
  const recipe = deployment.recipes[$("recipe").value];
  const dit = Object.keys(deployment.actors).find((name) => deployment.actors[name].variants);
  const generation = recipe?.template ?? {
    processor: { task: "t2i", preset: "flux1" },
    sampling: { dit: dit || "policy", sampler: { type: "grid", steps: 20 } },
  };
  const task = recipe?.generation.processor.task;
  const row = { prompt: $("prompt").value, ...recipe?.defaults };
  write(json({ row, generation }));
  options(
    $("field"),
    imageFields,
    { inpaint: "inpaint_image", qwen_layered: "clean_image", t2i_control: "control_image" }[task],
  );
  parts.clear();
  files($("attachments"), []);
  showError();
}

// Keep a large top-level seed intact even when the picker rewrites the JSON.
function updateRow(change) {
  const text = read();
  const data = JSON.parse(text);
  change(data.row);
  let formatted = json(data);
  if (typeof data.seed === "number" && !Number.isSafeInteger(data.seed)) {
    const digits = text.match(/"seed"\s*:\s*(-?\d+)/)?.[1];
    if (digits) formatted = formatted.replace(/("seed": )-?\d+/, "$1" + digits);
  }
  write(formatted);
  showError();
}
// The JSON is authoritative, even after moving a reference into a tile by hand.
function imageParts(row, remove) {
  const used = new Set();
  for (const input of [row, ...(Array.isArray(row?.tiles) ? row.tiles : [])]) {
    for (const name of imageFields) {
      const value = input?.[name];
      if (!value) continue;
      const images = Array.isArray(value) ? value : [value];
      for (const image of images) {
        if (image?.part) used.add(image.part);
      }
      if (remove && Array.isArray(value)) input[name] = value.filter((image) => image?.part !== remove);
      else if (remove && value.part === remove) delete input[name];
    }
  }
  return used;
}
function showParts() {
  files(
    $("attachments"),
    Array.from(parts, ([part, file]) => [
      part,
      file,
      () => {
        try {
          updateRow((row) => imageParts(row, part));
          parts.delete(part);
          showParts();
        } catch (error) {
          showError(error.message);
        }
      },
    ]),
  );
}
$("attachment").onchange = (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const key = $("field").value,
    part = "img" + ++serial;
  try {
    updateRow((row) => {
      if (key.endsWith("_images")) (row[key] ??= []).push({ part });
      else {
        const previous = row[key]?.part;
        row[key] = { part };
        if (!imageParts(row).has(previous)) parts.delete(previous);
      }
    });
    parts.set(part, file);
    if (key === "inpaint_image") $("field").value = "inpaint_mask";
    showParts();
  } catch (error) {
    showError(error.message);
  }
};
$("format").onclick = () => {
  try {
    updateRow(() => {});
  } catch (error) {
    showError(error.message);
  }
};
$("load").onclick = loadRecipe;
$("model").onchange = updateQuality;
$("size").onchange = () => {
  $("custom").hidden = $("size").value !== "custom";
};
$("more").onclick = () => $("count").stepUp();
$("less").onclick = () => $("count").stepDown();

function buildRequest() {
  const route = modes[mode][0];
  if (mode === "native") {
    const text = read();
    const data = JSON.parse(text);
    const label = data.row?.prompt || data.recipe || data.generation?.processor?.task || "Native";
    const used = imageParts(data.row);
    if (!used.size) return { mode, route, text, label };
    const form = new FormData();
    form.set("request", text);
    for (const part of used) {
      if (!parts.has(part)) throw new Error("Missing image attachment: " + part);
      form.set(part, parts.get(part));
    }
    return { mode, route, text, label, form };
  }
  const prompt = $("prompt").value.trim();
  if (!prompt) throw new Error("Enter a prompt to continue.");
  const custom = $("size").value === "custom";
  for (const id of custom ? ["count", "width", "height"] : ["count"]) {
    if (!$(id).value || !$(id).reportValidity()) throw new Error("Check the number of images and size.");
  }
  const size = custom ? $("width").value + "x" + $("height").value : $("size").value;
  const body = { model: $("model").value, prompt, quality, size, n: Number($("count").value) };
  if (mode === "generations") return { mode, route, text: json(body), label: prompt };
  if (!source.length || (mask && source.length !== 1))
    throw new Error(mask ? "A mask needs exactly one source image." : "Add at least one source image.");
  const form = new FormData();
  for (const [name, value] of Object.entries(body)) form.set(name, value);
  source.forEach((file) => form.append("image[]", file));
  if (mask) form.set("mask", mask);
  return {
    mode,
    route,
    label: prompt,
    form,
    text: json({ ...body, image: source.map((f) => f.name), mask: mask?.name }),
  };
}

$("composer").noValidate = true;
$("composer").onsubmit = (event) => {
  event.preventDefault();
  if ($("submit").disabled) return;
  try {
    showError();
    send(buildRequest());
    if (innerWidth <= 740) $("output").scrollIntoView({ block: "start" });
  } catch (error) {
    showError(error.message);
  }
};
document.addEventListener("keydown", (e) => {
  if (!e.defaultPrevented && !$("dialog").open && e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});
$("deployment").onclick = () => {
  const { device, world_size, concurrency, queue_size, recipes, ...settings } = deployment;
  const summary = element(
    "p",
    `${world_size} × ${device.toUpperCase()}   ·   ${concurrency} concurrent images   ·   ${queue_size} queue slots`,
  );
  const select = element("select");
  select.ariaLabel = "Deployment settings";
  select.append(new Option("Models, actors and defaults", ""));
  for (const key of Object.keys(recipes)) select.append(new Option("Recipe · " + key, key));
  const config = element("pre", json(settings));
  select.onchange = () => {
    const recipe = recipes[select.value];
    config.textContent = json(
      recipe ? { defaults: recipe.defaults, generation: recipe.generation } : settings,
    );
  };
  modal("Deployment", summary, select, config);
};

landscape($("art"));
try {
  const response = await fetch("v1/fc2/deployment");
  if (!response.ok) throw new Error("HTTP " + response.status);
  deployment = await response.json();
  $("deployment").disabled = false;
  $("count").max = deployment.concurrency + deployment.queue_size;
  $("status").textContent = "Connected";
  $("status").className = "live";
  const names = Object.keys(deployment.recipes);
  options($("recipe"), names, deployment.models[deployment.default_model]?.generations.auto);
  $("load").disabled = !names.length;
  if (!names.length) $("recipe").append(new Option("Custom", ""));
  for (const tab of document.querySelectorAll("[data-mode]")) {
    const action = tab.dataset.mode;
    tab.disabled = action !== "native" && !modelsFor(action).length;
    tab.onclick = () => changeMode(action);
  }
  changeMode(document.querySelector("[data-mode]:enabled").dataset.mode);
} catch (error) {
  $("status").textContent = "Unavailable";
  showError("Could not read deployment. " + error.message);
}
