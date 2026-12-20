const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

test("upload feedback follows the request outcome without losing a new selection", () => {
  const listeners = new Map();
  const element = (name) => ({
    addEventListener(type, handler) { listeners.set(`${name}:${type}`, handler); },
  });
  const input = {
    ...element("input"),
    files: [],
    set value(value) { if (value === "") this.files = []; },
  };
  const success = { hidden: true };
  const dialogForm = element("dialog-form");
  const elements = {
    "source-file": input,
    "file-selection": {},
    "upload-zone": element("zone"),
    "request-error": {},
    "upload-success": success,
    "delete-dialog": { ...element("dialog"), querySelector: () => dialogForm },
    "delete-filename": {},
  };
  let ready;
  const document = {
    body: element("body"),
    getElementById: (id) => elements[id],
    querySelector: () => ({ content: "csrf" }),
    addEventListener: (_, handler) => { ready = handler; },
  };
  vm.runInNewContext(readFileSync(join(__dirname, "../app/static/portal.js"), "utf8"), { document });
  ready();
  const fire = (name, type, event) => listeners.get(`${name}:${type}`)(event);
  const upload = { id: "upload-form" };
  const first = { name: "first.pdf" };
  const second = { name: "second.pdf" };

  input.files = [first];
  fire("body", "htmx:configRequest", { detail: { elt: upload, headers: {} } });
  assert.equal(success.hidden, true);
  input.files = [second];
  fire("body", "htmx:afterRequest", { detail: { elt: upload, successful: true } });
  assert.equal(success.hidden, false);
  assert.match(success.textContent, /first\.pdf.*successfully/);
  assert.equal(input.files[0], second);

  fire("input", "change", {});
  assert.equal(success.hidden, true);
  fire("body", "htmx:configRequest", { detail: { elt: upload, headers: {} } });
  fire("body", "htmx:afterRequest", { detail: { elt: upload, successful: false } });
  assert.equal(success.hidden, true);
  assert.equal(input.files[0], second);

  fire("body", "htmx:configRequest", { detail: { elt: upload, headers: {} } });
  fire("body", "htmx:afterRequest", { detail: { elt: upload, successful: true } });
  assert.equal(success.hidden, false);
  assert.equal(input.files.length, 0);
});
