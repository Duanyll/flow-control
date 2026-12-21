export const $ = (id) => document.getElementById(id);
export const json = (v) => JSON.stringify(v, null, 2);
export function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
export function button(text, action, className = "link") {
  const node = element("button", text, className);
  node.type = "button";
  node.onclick = action;
  return node;
}
export function modal(title, ...children) {
  $("title").textContent = title;
  $("content").replaceChildren(...children);
  $("dialog").showModal();
  $("dialog").scrollTop = 0;
}
$("close").onclick = () => $("dialog").close();
$("dialog").onclose = () => $("content").replaceChildren();

const jobs = [];
let selected;
function thumbnail(url) {
  const image = element("img", null, "thumb");
  image.src = url;
  image.alt = "";
  return image;
}

function unpack(job, body) {
  job.response = { ...body, data: [] };
  for (const [i, item] of body.data.entries()) {
    const metadata = {};
    for (const [field, value] of Object.entries(item)) {
      if (field !== "b64_json" && !field.endsWith("_image") && !field.endsWith("_images")) {
        metadata[field] = value;
        continue;
      }
      const images = Array.isArray(value) ? value : [value];
      for (const [layer, b64] of images.entries()) {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const url = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
        const type = field === "b64_json" ? "image" : field;
        const name = `${i + 1} · ${type}${images.length > 1 ? " " + (layer + 1) : ""}`;
        job.outputs.push({ url, name });
      }
      metadata[field] = `[${images.length} PNG]`;
    }
    job.response.data.push(metadata);
  }
}

function discard(job) {
  job.outputs.forEach((item) => URL.revokeObjectURL(item.url));
  jobs.splice(jobs.indexOf(job), 1);
}

function renderJobs() {
  $("total").textContent = jobs.length;
  $("clear").disabled = !jobs.some((job) => !job.controller);
  $("jobs").replaceChildren();
  for (const job of jobs) {
    const row = element("div", null, "job" + (job === selected ? " selected" : ""));
    const view = button(
      "",
      () => {
        select(job);
        $("output").scrollIntoView({ block: "nearest" });
      },
      "",
    );
    view.append(
      job.outputs.length ? thumbnail(job.outputs[0].url) : element("code", "#" + job.id, "thumb"),
      element("span", job.label, "space"),
      element("span", job.time, "subtle"),
      element("span", job.elapsed, "subtle"),
      element("i", job.state, job.state.toLowerCase()),
    );
    row.append(
      view,
      job.controller
        ? button("Cancel", () => job.controller.abort())
        : button("Resend", () => send(job.request)),
    );
    $("jobs").append(row);
  }
}
$("clear").onclick = () => {
  jobs.filter((j) => !j.controller).forEach(discard);
  select(jobs.includes(selected) ? selected : jobs[0]);
};

function select(job) {
  selected = job;
  renderJobs();
  $("empty").hidden = !!job;
  $("details").hidden = !job;
  $("summary").textContent = job ? `#${job.id} · ${job.request.mode}` : "";
  const output = job?.outputs[job.index];
  $("gallery").replaceChildren();
  $("notice").replaceChildren();
  $("notice").hidden = !job || !!output;
  $("zoom").disabled = $("preview").hidden = !output;
  $("preview").removeAttribute("src");
  $("download").removeAttribute("href");
  if (!job) return;
  $("metadata").textContent = [
    job.elapsed,
    job.response?.seed != null ? "Seed " + job.response.seed : "",
    output?.name,
  ]
    .filter(Boolean)
    .join("   ·   ");
  if (!output) {
    $("notice").className = job.controller ? "running" : "";
    $("notice").textContent = job.error || (job.controller ? "Waiting for output…" : job.state);
    if (job.controller) $("notice").append(button("Cancel request", () => job.controller.abort(), ""));
    return;
  }
  $("preview").src = $("download").href = output.url;
  $("download").download = `fc2-${job.id}-${output.name.replaceAll(" · ", "-")}.png`;
  if (job.outputs.length > 1)
    job.outputs.forEach(({ url, name }, index) => {
      const choose = button(
        name,
        () => {
          job.index = index;
          select(job);
        },
        "",
      );
      choose.prepend(thumbnail(url));
      choose.setAttribute("aria-pressed", index === job.index);
      $("gallery").append(choose);
    });
}

$("inspect").onclick = () => {
  const job = selected;
  modal(
    "Request #" + job.id,
    element("code", "POST /" + job.request.route),
    element("pre", job.request.text),
    element("b", "Response"),
    element("pre", job.response ? json(job.response) : job.error || job.state),
  );
};
$("zoom").onclick = $("preview").onclick = () => {
  const image = element("img");
  image.src = $("preview").src;
  image.alt = $("preview").alt;
  modal($("metadata").textContent, image);
};

let nextID = 1;
export async function send(request) {
  const job = {
    request,
    id: nextID++,
    label: request.label,
    index: 0,
    outputs: [],
    controller: new AbortController(),
    state: "Running",
    elapsed: "",
    time: new Date().toLocaleTimeString([], { hour12: false }),
  };
  jobs.unshift(job);
  select(job);
  const { signal } = job.controller;
  const started = performance.now();
  try {
    const options = request.form
      ? { body: request.form }
      : { headers: { "Content-Type": "application/json" }, body: request.text };
    const response = await fetch(request.route, { method: "POST", signal, ...options });
    const raw = await response.text();
    signal.throwIfAborted();
    if (!response.ok) {
      let message = raw;
      try {
        message = JSON.parse(raw).error.message;
      } catch {}
      throw new Error(`HTTP ${response.status} · ${message}`);
    }
    // FC2 seeds are 63-bit integers. Keep the original digits for replay.
    const body = JSON.parse(raw);
    if ("seed" in body) body.seed = raw.match(/"seed"\s*:\s*(-?\d+)/)?.[1] ?? body.seed;
    unpack(job, body);
    job.state = "Done";
  } catch (error) {
    job.state = signal.aborted ? "Cancelled" : "Failed";
    if (!signal.aborted) job.error = error.message;
  } finally {
    job.controller = null;
    job.elapsed = ((performance.now() - started) / 1000).toFixed(2) + " s";
    jobs
      .filter((j) => !j.controller && j !== selected)
      .slice(selected?.controller ? 12 : 11)
      .forEach(discard);
    if (job === selected) select(job);
    else renderJobs();
  }
}
