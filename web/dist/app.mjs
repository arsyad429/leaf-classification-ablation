import {classifyImage} from "./inference.mjs";

const maxBytes = 15 * 1024 * 1024;
const formats = new Set(["image/jpeg", "image/png", "image/webp"]);
const model = fetch(new URL("assets/model.json", import.meta.url)).then(response => {
  if (!response.ok) throw new Error("Model loading failed");
  return response.json();
});
const preview = document.querySelector("#preview");
const result = document.querySelector("#result");
const status = document.querySelector("#status");
const votes = document.querySelector("#votes");
const uploader = document.querySelector("#file");
const drop = document.querySelector("#drop-target");
const samples = [...document.querySelectorAll("[data-image]")];
const sourceLabel = document.querySelector("#source-label");
let currentRequest = 0;
let previewObjectUrl;

function feedback(message = "") {
  status.textContent = message;
  status.hidden = !message;
}

function render(ranking) {
  result.textContent = ranking[0].label;
  votes.replaceChildren(...ranking.map(({label, votes: count}) => {
    const row = document.createElement("li");
    row.className = "vote";
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("span");
    track.className = "vote-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "vote-fill";
    fill.style.setProperty("--votes", count);
    track.append(fill);
    const score = document.createElement("b");
    score.textContent = count;
    row.append(name, track, score);
    return row;
  }));
}

async function predict(source, filename, selectedSample) {
  const request = ++currentRequest;
  feedback();
  result.textContent = "Menganalisis foto…";
  votes.replaceChildren();
  try {
    const parameters = await model.catch(() => { throw new Error("Model gagal dimuat. Muat ulang halaman untuk mencoba lagi."); });
    const ranking = await classifyImage(source, parameters).catch(() => { throw new Error("Foto gagal dibaca. Pilih file JPG, PNG, atau WebP lain."); });
    if (request !== currentRequest) return;
    preview.src = selectedSample?.dataset.preview || source;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = selectedSample ? undefined : source;
    drop.classList.toggle("user-image", !selectedSample);
    sourceLabel.textContent = filename;
    samples.forEach(button => button.setAttribute("aria-pressed", String(button === selectedSample)));
    render(ranking);
  } catch (error) {
    if (request === currentRequest) {
      result.textContent = "Klasifikasi gagal";
      feedback(error.message);
    }
  } finally {
    if (!selectedSample && source !== previewObjectUrl) URL.revokeObjectURL(source);
  }
}

function useFile(file) {
  if (!file) return;
  if ((file.type && !formats.has(file.type)) || !file.size || file.size > maxBytes) {
    feedback("Pilih foto JPG, PNG, atau WebP dengan ukuran hingga 15 MB.");
    return;
  }
  void predict(URL.createObjectURL(file), file.name);
}

document.querySelector("#upload").addEventListener("click", () => uploader.click());
uploader.addEventListener("change", () => {
  useFile(uploader.files[0]);
  uploader.value = "";
});
for (const button of samples) {
  button.addEventListener("click", () => void predict(button.dataset.image, "Foto contoh", button));
}
const dragMessage = document.querySelector("#drag-message");
function dragState(active) {
  drop.classList.toggle("dragging", active);
  dragMessage.hidden = !active;
}
drop.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  dragState(true);
});
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) dragState(false);
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  dragState(false);
  useFile(event.dataTransfer.files[0]);
});
const initialSample = samples.find(button => button.getAttribute("aria-pressed") === "true");
void predict(initialSample.dataset.image, "Foto contoh", initialSample);
