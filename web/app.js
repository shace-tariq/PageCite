"use strict";
const API = (window.PAGECITE_API || "").replace(/\/$/, "");
const $ = (id) => document.getElementById(id);
const SAMPLE = "northwind_handbook.pdf";
const SAMPLE_Q = [
  "How many days of paid annual leave do full-time employees get?",
  "Within how many days must an expense claim be submitted?",
  "What is the minimum length of a password?",
  "Does the company pay for a pet insurance plan?",
];
// A random id per browser tab. It is the only thing tying uploaded PDFs to a visitor, and it is never stored.
const sid = sessionStorage.getItem("pc-sid") || (() => { const v = crypto.randomUUID(); sessionStorage.setItem("pc-sid", v); return v; })();
let history = [];
let busy = false;
let mine = [];          // this visitor's own PDFs (private)
let useSample = false;  // whether the shared sample handbook is searched too

const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const r = await fetch(API + path, { ...opts, headers: { ...(opts.headers || {}), "X-Session": sid } });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r;
}
const json = (path, body) => api(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json());

function problem(msg) { const p = $("problem"); p.textContent = msg || ""; p.hidden = !msg; }

// Wake the (free, sleeping) server in the background so the page itself never waits for it.
let warm = null;
function wake() {
  if (warm) return warm;
  const pill = $("srv");
  pill.textContent = "Waking the server"; pill.className = "pill warm";
  warm = api("/api/health").then(() => { pill.textContent = "Ready"; pill.className = "pill"; return true; })
    .catch(() => { pill.textContent = "Server unreachable"; warm = null; return false; });
  return warm;
}

function render() {
  const any = useSample || mine.length;
  $("start").hidden = !!any; $("chat").hidden = !any;
  if (!any) return;
  const names = [...(useSample ? ["sample handbook"] : []), ...mine];
  $("docs").textContent = "Searching: " + names.join(", ");
  $("sampleRow").hidden = !mine.length; $("useSample").checked = useSample;
  $("privacy").hidden = !mine.length; $("rmMine").hidden = !mine.length;
  if (!$("log").children.length) renderSuggestions();
  $("q").focus({ preventScroll: true });
}
function renderSuggestions() {
  const box = $("suggest"); box.innerHTML = "";
  if (!useSample) return;
  SAMPLE_Q.forEach((q) => { const b = document.createElement("button"); b.className = "chip"; b.textContent = q; b.onclick = () => ask(q); box.appendChild(b); });
  const n = document.createElement("div"); n.className = "note"; n.style.flexBasis = "100%";
  n.textContent = "The last one isn't in the handbook. Watch it refuse instead of guessing."; box.appendChild(n);
}

function citeHtml(text, citations) {
  let h = esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  h = h.replace(/\[([^\[\]]+?),\s*(?:pages?|pp?\.?)\s*(\d+)\]/gi, (m, src, pg) => {
    const hit = citations.find((c) => c.page === +pg && (c.source.toLowerCase() === src.trim().toLowerCase() || c.source.toLowerCase().replace(/\.pdf$/, "") === src.trim().toLowerCase().replace(/\.pdf$/, "")));
    return hit ? `<button class="cite" data-s="${esc(hit.source)}" data-p="${hit.page}">p. ${hit.page}</button>` : m;
  });
  return h.split(/\n{2,}/).map((p) => "<p>" + p.replace(/\n/g, "<br>") + "</p>").join("");
}

function addMsg(cls, html) {
  const d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html;
  $("log").appendChild(d); d.scrollIntoView({ block: "nearest", behavior: "smooth" }); return d;
}

async function ask(q) {
  q = (q || "").trim();
  if (!q || busy) return;
  busy = true; $("send").disabled = true; $("q").value = ""; $("suggest").innerHTML = "";
  addMsg("user", esc(q));
  const bot = addMsg("bot", '<div class="who">PageCite</div><div class="body dots"><span></span><span></span><span></span></div><div class="note" id="wait"></div>');
  const slow = setTimeout(() => { const w = bot.querySelector("#wait"); if (w) w.textContent = "The free server may be waking up. The first question can take up to a minute."; }, 4000);
  try {
    await wake();
    const r = await json("/api/ask", { question: q, history, use_sample: useSample });
    clearTimeout(slow);
    const sources = r.citations.length
      ? `<div class="sources">Sources: ${r.citations.map((c) => `<button class="cite" data-s="${esc(c.source)}" data-p="${c.page}">${esc(c.source)} p. ${c.page}</button>`).join("")}</div>` : "";
    const ev = r.evidence.length
      ? `<details><summary>Evidence: ${r.evidence.length} passages the answer was based on</summary>${r.evidence.map((e) => `<div class="ev"><b>${esc(e.source)}, p. ${e.page}</b> (relevance ${e.score})<br>${esc(e.text)}</div>`).join("")}</details>` : "";
    const ign = r.ignored_citations ? `<div class="note">Ignored ${r.ignored_citations} citation(s) that pointed to pages not retrieved or that don't contain the claim.</div>` : "";
    bot.className = "msg bot" + (r.refused ? " refused" : "");
    bot.innerHTML = `<div class="who">PageCite${r.refused ? " · not in the documents" : ""}</div><div class="body">${citeHtml(r.text, r.citations)}</div>${sources}${ign}${ev}`;
    history.push({ role: "user", content: q }, { role: "assistant", content: r.text });
    history = history.slice(-8);
  } catch (e) {
    clearTimeout(slow);
    bot.innerHTML = `<div class="who">PageCite</div><div class="body err">${esc(e.message)}</div>`;
  }
  busy = false; $("send").disabled = false; $("q").focus({ preventScroll: true });
}

function loadSample() { problem(""); useSample = true; render(); wake(); }

async function upload(files) {
  if (!files.length) return;
  problem("");
  const labels = [$("drop").firstChild, $("addLabel").firstChild];
  labels[0].textContent = "Reading and indexing... "; labels[1].textContent = "Indexing... ";
  const fd = new FormData(); [...files].forEach((f) => fd.append("files", f));
  try {
    await wake();
    const r = await (await api("/api/upload", { method: "POST", body: fd })).json();
    mine = r.mine; useSample = false; history = []; $("log").innerHTML = ""; render();
  } catch (e) { problem(e.message); }
  labels[0].textContent = "Drop PDFs here or click to choose"; labels[1].textContent = "Add PDFs";
  $("file").value = ""; $("file2").value = "";
}

async function removeMine() {
  try { await api("/api/mine", { method: "DELETE" }); } catch (e) { problem(e.message); return; }
  mine = []; history = []; $("log").innerHTML = ""; render();
}

document.addEventListener("click", (e) => {
  const c = e.target.closest(".cite"); if (!c) return;
  $("vt").textContent = `${c.dataset.s}, page ${c.dataset.p}`;
  $("vi").src = `${API}/api/page?source=${encodeURIComponent(c.dataset.s)}&page=${c.dataset.p}&sid=${sid}`;
  $("viewer").showModal();
});
$("vx").onclick = () => $("viewer").close();
$("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) $("viewer").close(); });
$("form").onsubmit = (e) => { e.preventDefault(); ask($("q").value); };
$("sampleBtn").onclick = loadSample;
$("file").onchange = (e) => upload(e.target.files);
$("file2").onchange = (e) => upload(e.target.files);
$("rmMine").onclick = removeMine;
$("useSample").onchange = (e) => { useSample = e.target.checked; if (!useSample && !mine.length) useSample = true; $("log").innerHTML = ""; history = []; render(); };
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => { e.preventDefault(); $("drop").classList.remove("over"); upload(e.dataTransfer.files); };
$("reset").onclick = () => { history = []; $("log").innerHTML = ""; renderSuggestions(); };

// On load: wake the server quietly, and pick up PDFs this tab uploaded earlier (before a reload).
wake().then(async (ok) => {
  if (!ok) return;
  try {
    const s = await (await api("/api/status")).json();
    if (!s.uploads) { $("uploadCard").hidden = true; $("addLabel").hidden = true; }
    if (s.max_upload_mb) $("maxmb").textContent = s.max_upload_mb;
    if (s.ttl_hours) $("ttl").textContent = s.ttl_hours;
    if (s.error) problem(s.error);
    if (s.mine.length) { mine = s.mine; render(); }
  } catch (_) {}
});
