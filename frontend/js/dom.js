// Tiny DOM helpers. Text always goes through textContent: API data is never parsed as HTML.
const SVG_NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  fill(node, attrs, children);
  return node;
}

export function s(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  fill(node, attrs, children);
  return node;
}

function fill(node, attrs, children) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.setAttribute("class", value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function setPanel(id, ...nodes) {
  const panel = document.getElementById(id);
  const body = panel.querySelector(".body") ?? panel;
  body.replaceChildren(...nodes.flat());
  panel.setAttribute("aria-busy", "false");
}

export const empty = (text) => h("p", { class: "empty" }, text);
export const errorBox = (text) => h("p", { class: "error", role: "alert" }, text);
