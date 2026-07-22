import { elements } from "./dom.js";

export function showStatus(message, type) {
  elements.statusMessage.textContent = message;
  elements.statusMessage.className = `status-message ${type}`;
  setTimeout(() => {
    elements.statusMessage.className = "status-message";
  }, 5000);
}

export function setChatBusyState(isBusy) {
  elements.sendBtn.textContent = isBusy ? "Stop" : "Send";
  elements.sendBtn.setAttribute(
    "aria-label",
    isBusy ? "Stop the current response" : "Send a message",
  );
  elements.chatInput.placeholder = isBusy
    ? "Waiting for response..."
    : "Ask me anything...";
}

export function displayFiles(files) {
  elements.filesList.innerHTML = files.length
    ? files
        .map((file) => `<div class="file-badge">${escapeHtml(file)}</div>`)
        .join("")
    : '<div class="no-files">No files uploaded yet</div>';
}

export function addMessage(text, sender, sources = []) {
  const message = document.createElement("div");
  message.className = `message ${sender}`;
  let content = `<div class="message-content">${escapeHtml(text)}`;

  if (sender === "bot" && sources.length) {
    content += '<div class="sources"><strong>Sources:</strong><br>';
    content += sources
      .map(
        (source) =>
          `<span class="source-tag">${escapeHtml(source.source)} (p${source.page})</span>`,
      )
      .join("");
    content += "</div>";
  }

  message.innerHTML = `${content}</div>`;
  elements.messages.appendChild(message);
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

export function addLoadingMessage() {
  const message = document.createElement("div");
  const id = `loading-${Date.now()}`;
  message.id = id;
  message.className = "message bot";
  message.innerHTML = `<div class="message-content"><div class="loading">
    <div class="loading-dot"></div><div class="loading-dot"></div><div class="loading-dot"></div>
  </div></div>`;
  elements.messages.appendChild(message);
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return id;
}

export function removeLoadingMessage(id) {
  document.getElementById(id)?.remove();
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}
