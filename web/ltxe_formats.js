/**
 * LTXE Resolution Plan / LTXE Pad Frames - your own delivery formats (ledger L7.116 part 2).
 *
 * Right-click the node: save the current size as a format, import a formats JSON file, export yours. The list lives in
 * the ComfyUI user directory (default/ltx_enhanced/formats.json) and is read and written only through core's own
 * user-scoped /userdata route, so this pack adds no server route. The Python side validates every row again and lists
 * the formats at the end of the `format` combo; after a write the node definitions are reloaded so every LTXE node
 * (inside subgraphs too) sees them at once. Schema: {"schema": 1, "formats": [{name, width, height, par}]}.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_IDS = new Set(["LTXE_ResolutionPlan", "LTXE_PadFrames"]);
const FILE = "ltx_enhanced/formats.json";
const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9_ .:()+-]{0,63}$/;
const MAX_SIDE = 16384;

const byName = (node, name) => node.widgets?.find((w) => w.name === name);

function toast(severity, detail) {
  try {
    app.extensionManager?.toast?.add({ severity, summary: "LTXE formats", detail, life: 5000 });
  } catch (_e) {
    /* no toast service */
  }
  if (severity === "error") console.warn("[LTXE formats]", detail);
}

async function askName(defaultValue) {
  const dlg = app.extensionManager?.dialog;
  if (dlg?.prompt) {
    return dlg.prompt({ title: "Save LTXE format", message: "Format name (letters, digits, space, _ . : ( ) + -)", defaultValue });
  }
  return window.prompt("Format name", defaultValue);
}

async function readFormats() {
  const r = await api.getUserData(FILE);
  if (r.status === 404) return [];
  if (!r.ok) throw new Error(`reading ${FILE} failed (${r.status})`);
  const doc = await r.json();
  const rows = Array.isArray(doc) ? doc : doc?.formats;
  return Array.isArray(rows) ? rows.filter((f) => f && typeof f === "object") : [];
}

async function writeFormats(rows) {
  await api.storeUserData(FILE, { schema: 1, formats: rows }, { overwrite: true, stringify: true, throwOnError: true });
  // node definitions are re-read, so the new labels come from the server (same text as Python makes)
  try {
    await app.refreshComboInNodes?.();
  } catch (_e) {
    toast("warn", "Saved. Press R (refresh node definitions) to see it in the format list.");
  }
}

function clean(row) {
  const name = String(row?.name ?? "").trim();
  const width = Number(row?.width);
  const height = Number(row?.height);
  const par = Number(row?.par ?? 1);
  if (!NAME_RE.test(name)) return null;
  if (![width, height].every((v) => Number.isInteger(v) && v >= 1 && v <= MAX_SIDE)) return null;
  if (!(par >= 0.1 && par <= 10)) return null;
  return { name, width, height, par };
}

function merge(rows, incoming) {
  const out = rows.slice();
  for (const f of incoming) {
    const i = out.findIndex((r) => r.name === f.name);
    if (i >= 0) out[i] = f;
    else out.push(f);
  }
  return out;
}

/** The node's current delivery size: the chosen format, else custom / a named target size. */
function currentSize(node) {
  const fmt = String(byName(node, "format")?.value ?? "use target");
  let m = fmt.match(/ (\d+)x(\d+)(?: PAR ([0-9.]+))?$/);
  if (fmt !== "use target" && m) return { width: +m[1], height: +m[2], par: m[3] ? +m[3] : 1 };
  const par = Number(byName(node, "pixel_aspect")?.value ?? 1) || 1;
  const target = String(byName(node, "target")?.value ?? "");
  if (target === "custom") {
    return { width: Number(byName(node, "custom_width")?.value), height: Number(byName(node, "custom_height")?.value), par };
  }
  m = target.match(/\((\d+)x(\d+)\)/);
  return m ? { width: +m[1], height: +m[2], par } : null;
}

/** Names of the built-in formats in the node's format list (the user's own rows are left out by name). */
function builtinNames(node, userRows) {
  const mine = new Set(userRows.map((r) => String(r?.name ?? "")));
  const opts = byName(node, "format")?.options?.values;
  const out = new Set();
  for (const label of Array.isArray(opts) ? opts : []) {
    const m = String(label).match(/^(.+) \d+x\d+(?: PAR \S+)?$/);
    if (m && !mine.has(m[1])) out.add(m[1]);
  }
  return out;
}

async function saveCurrent(node) {
  const size = currentSize(node);
  if (!size) {
    toast("warn", "Pick target 'custom' (or a named size) first: 'source size' has no fixed size to save.");
    return;
  }
  const name = await askName(`My_${size.width}x${size.height}`);
  if (name == null) return;
  const row = clean({ name, ...size });
  if (!row) {
    toast("error", "Not saved: use letters, digits, space and _ . : ( ) + - (up to 64 characters).");
    return;
  }
  const rows = await readFormats();
  if (builtinNames(node, rows).has(row.name)) {
    // the server skips a user row whose label equals a built-in one (only a log line), so never report "Saved"
    toast("error", `Not saved: '${row.name}' is a built-in format name. Pick another name.`);
    return;
  }
  const old = rows.find((r) => r.name === row.name);
  await writeFormats(merge(rows, [row]));
  toast("success", `Saved '${row.name}' ${row.width}x${row.height}${row.par !== 1 ? ` PAR ${row.par}` : ""}.`
    + (old && (old.width !== row.width || old.height !== row.height || Number(old.par ?? 1) !== row.par)
      ? " Workflows that used its old size keep working and now get the new size." : ""));
}

function importFile() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".json,application/json";
  input.onchange = async () => {
    try {
      const file = input.files?.[0];
      if (!file) return;
      if (file.size > 1_000_000) throw new Error("file larger than 1 MB");
      const doc = JSON.parse(await file.text());
      const rows = Array.isArray(doc) ? doc : doc?.formats;
      if (!Array.isArray(rows)) throw new Error('expected {"formats": [...]} or a list');
      const good = rows.map(clean).filter(Boolean);
      await writeFormats(merge(await readFormats(), good));
      toast("success", `Imported ${good.length} format(s)` + (good.length < rows.length ? `, skipped ${rows.length - good.length} invalid.` : "."));
    } catch (e) {
      toast("error", `Import failed: ${e?.message ?? e}`);
    }
  };
  input.click();
}

async function exportFile() {
  const rows = await readFormats();
  const blob = new Blob([JSON.stringify({ schema: 1, formats: rows }, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "ltx_enhanced_formats.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  toast("info", `Exported ${rows.length} format(s).`);
}

const guarded = (fn) => () => {
  Promise.resolve()
    .then(fn)
    .catch((e) => toast("error", `${e?.message ?? e}`));
};

app.registerExtension({
  name: "C2C.LTXEnhanced.Formats",

  getNodeMenuItems(node) {
    if (!NODE_IDS.has(node?.comfyClass ?? node?.type)) return [];
    // flat entries: the Nodes 2.0 context menu (fe 1.53.10) did not open an extension submenu in the live check
    return [
      null,
      { content: "LTXE formats: save current size as a format...", callback: guarded(() => saveCurrent(node)) },
      { content: "LTXE formats: import JSON...", callback: guarded(importFile) },
      { content: "LTXE formats: export my formats JSON", callback: guarded(exportFile) },
    ];
  },
});
