import test from "node:test";
import assert from "node:assert/strict";

import {
  applyBufferAction,
  formatErrorMessage,
  handleShortcutKey,
  isSecureCameraContext,
} from "../js/app.js";

test("applyBufferAction handles append, space, backspace, clear", () => {
  let buf = "";
  buf = applyBufferAction(buf, "append", "H");
  buf = applyBufferAction(buf, "append", "I");
  assert.equal(buf, "HI");
  buf = applyBufferAction(buf, "space");
  assert.equal(buf, "HI ");
  buf = applyBufferAction(buf, "backspace");
  assert.equal(buf, "HI");
  buf = applyBufferAction(buf, "clear");
  assert.equal(buf, "");
});

test("handleShortcutKey respects focused input and maps desktop-equivalent keys", () => {
  assert.equal(handleShortcutKey(" ", false), "space");
  assert.equal(handleShortcutKey(" ", true), null);
  assert.equal(handleShortcutKey("Backspace", false), "backspace");
  assert.equal(handleShortcutKey("Backspace", true), null);
  assert.equal(handleShortcutKey("Enter", false), "speak");
  assert.equal(handleShortcutKey("Enter", true), null);
  assert.equal(handleShortcutKey("Tab", false), "copy");
  assert.equal(handleShortcutKey("Escape", true), "clear");
});

test("isSecureCameraContext and formatErrorMessage cover camera/model failures", () => {
  assert.equal(isSecureCameraContext(false, "example.com"), false);
  assert.equal(isSecureCameraContext(false, "localhost"), true);
  assert.equal(isSecureCameraContext(true, "example.com"), true);

  assert.match(formatErrorMessage("PERMISSION_DENIED"), /permission denied/i);
  assert.match(formatErrorMessage("NO_CAMERA"), /no webcam/i);
  assert.match(formatErrorMessage("INSECURE_CONTEXT"), /HTTPS/i);
  assert.match(formatErrorMessage("MODEL_FAILED", "404"), /404/);
});
