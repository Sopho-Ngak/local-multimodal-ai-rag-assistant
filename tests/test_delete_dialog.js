const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function setup() {
  const listeners = new Map();
  const element = (name) => ({
    addEventListener(type, handler) {
      listeners.set(`${name}:${type}`, handler);
    },
  });
  const body = element("body");
  const form = element("dialog-form");
  const dialog = {
    ...element("dialog"),
    querySelector: () => form,
    showModal() { this.open = true; },
    close() { this.open = false; },
  };
  const filename = {};
  const elements = {
    "source-file": element("input"),
    "file-selection": {},
    "upload-zone": element("zone"),
    "request-error": {},
    "delete-dialog": dialog,
    "delete-filename": filename,
  };
  let ready;
  const document = {
    body,
    getElementById: (id) => elements[id],
    addEventListener: (_, handler) => { ready = handler; },
  };
  const script = readFileSync(join(__dirname, "../app/static/portal.js"), "utf8");
  vm.runInNewContext(script, { document });
  ready();

  const fire = (name, type, event) => listeners.get(`${name}:${type}`)(event);
  const request = (name, issueRequest) => {
    const event = {
      detail: {
        elt: { closest: () => ({ dataset: { deleteFilename: name } }) },
        issueRequest,
      },
      preventDefault() { this.prevented = true; },
    };
    fire("body", "htmx:confirm", event);
    return event;
  };
  return { dialog, filename, fire, request };
}

test("delete requires confirmation and cancellations never issue a request", () => {
  const { dialog, filename, fire, request } = setup();
  const requests = [];
  const send = (skipConfirmation) => requests.push(skipConfirmation);

  let intercepted = false;
  fire("body", "htmx:confirm", {
    detail: { elt: { closest: () => null } },
    preventDefault() { intercepted = true; },
  });
  assert.equal(intercepted, false);

  assert.equal(request("notes <draft>.pdf", send).prevented, true);
  assert.equal(dialog.open, true);
  assert.equal(filename.textContent, "notes <draft>.pdf");
  fire("dialog-form", "submit", { submitter: { value: "cancel" } });
  assert.deepEqual(requests, []);

  request("second.txt", send);
  let prevented = false;
  fire("dialog", "keydown", { key: "Escape", preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(dialog.open, false);
  assert.deepEqual(requests, []);

  request("second.txt", send);
  assert.equal(filename.textContent, "second.txt");
  fire("dialog-form", "submit", { submitter: { value: "delete" } });
  assert.deepEqual(requests, [true]);
});
