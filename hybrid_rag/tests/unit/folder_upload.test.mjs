import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInThisContext } from "node:vm";

globalThis.window = globalThis;
const script = readFileSync(new URL("../../ui/folder_upload.js", import.meta.url), "utf8");
runInThisContext(script);
runInThisContext(script);

test("dropped folders retain distinct paths in the multipart filenames", async () => {
  const form = new FormData();
  for (const path of ["/docs/library/index.txt", "/docs/reference/index.txt"]) {
    const file = new File([path], "index.txt");
    Object.defineProperty(file, "relativePath", { value: path });
    form.append(file.name, file, file.name);
  }
  const body = await new Request("https://example.test", { method: "POST", body: form }).text();
  assert.match(body, /filename="docs\/library\/index.txt"/);
  assert.match(body, /filename="docs\/reference\/index.txt"/);
});

test("ordinary files, picker paths, explicit filenames and text fields remain intact", () => {
  const form = new FormData();
  const file = new File(["text"], "note.txt");
  Object.defineProperty(file, "relativePath", { value: "./note.txt" });
  form.append("plain", file, file.name);
  form.append("renamed", file, "other.txt");
  form.append("default", file);
  form.append("text", "value");
  const picked = new File(["text"], "index.txt");
  Object.defineProperty(picked, "webkitRelativePath", { value: "docs/index.txt" });
  form.append("picked", picked, picked.webkitRelativePath);
  assert.equal(form.get("plain").name, "note.txt");
  assert.equal(form.get("renamed").name, "other.txt");
  assert.equal(form.get("default").name, "note.txt");
  assert.equal(form.get("text"), "value");
  assert.equal(form.get("picked").name, "docs/index.txt");
});
