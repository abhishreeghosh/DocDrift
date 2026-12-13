"use strict";

const form = document.querySelector("#scan-form");
const projectPath = document.querySelector("#project-path");
const docsPaths = document.querySelector("#docs-paths");
const scanButton = document.querySelector("#scan-button");
const results = document.querySelector("#results");
const status = document.querySelector("#status");
const findingList = document.querySelector("#finding-list");

function showStatus(title, message, kind = "") {
  findingList.replaceChildren();
  status.hidden = false;
  status.className = `status ${kind}`.trim();
  status.replaceChildren();

  const heading = document.createElement("h2");
  heading.textContent = title;
  const description = document.createElement("p");
  description.textContent = message;
  status.append(heading, description);
}

function addFinding(finding) {
  const card = document.createElement("article");
  card.className = "finding";

  const top = document.createElement("div");
  top.className = "finding-top";
  const severity = document.createElement("span");
  severity.className = "severity";
  severity.textContent = finding.severity || "finding";
  const rule = document.createElement("span");
  rule.className = "rule";
  rule.textContent = finding.rule_id || "unknown rule";
  const location = document.createElement("span");
  location.className = "location";
  location.textContent = `${finding.path || "unknown file"}:${finding.line || 1}`;
  top.append(severity, rule, location);

  const message = document.createElement("p");
  message.className = "finding-message";
  message.textContent = finding.message || "Potential documentation drift.";
  card.append(top, message);

  if (finding.evidence) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Evidence · confidence ${Math.round((finding.confidence || 0) * 100)}%`;
    const evidence = document.createElement("p");
    evidence.textContent = finding.evidence;
    details.append(summary, evidence);
    card.append(details);
  }
  findingList.append(card);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const docs = docsPaths.value
    .split(/\r?\n/)
    .map((value) => value.trim())
    .filter(Boolean);
  scanButton.disabled = true;
  scanButton.setAttribute("aria-busy", "true");
  results.setAttribute("aria-busy", "true");
  showStatus("Scanning project…", "Reading Python source and Markdown locally.");

  try {
    const response = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_path: projectPath.value.trim(), docs }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : "Check the project path and documentation paths.";
      throw new Error(detail);
    }
    status.hidden = true;
    findingList.replaceChildren();
    if (payload.count === 0) {
      showStatus("No documentation drift found", "The selected Markdown files match the statically checked Python references.", "success");
      return;
    }
    const heading = document.createElement("div");
    heading.className = "summary";
    const title = document.createElement("h2");
    title.textContent = "Review these findings";
    const count = document.createElement("span");
    count.className = "summary-count";
    count.textContent = `${payload.count} finding${payload.count === 1 ? "" : "s"}`;
    heading.append(title, count);
    findingList.append(heading);
    for (const finding of payload.findings) addFinding(finding);
  } catch (error) {
    showStatus("Could not run the check", error instanceof Error ? error.message : "Unexpected error.", "error");
  } finally {
    scanButton.disabled = false;
    scanButton.removeAttribute("aria-busy");
    results.setAttribute("aria-busy", "false");
  }
});
