import { elements } from "./dom.js";
import { loadUploadedFiles, uploadFile } from "./files.js";
import { cancelPendingRequest, sendMessage } from "./chat.js";

function initialiseEvents() {
  elements.fileInput.addEventListener("change", () => {
    const fileName = elements.fileInput.files[0]?.name || "";
    elements.fileName.textContent = fileName || "No file selected";
    elements.uploadBtn.disabled = !fileName;
  });

  elements.uploadBtn.addEventListener("click", uploadFile);
  elements.sendBtn.addEventListener("click", () => {
    if (elements.sendBtn.textContent === "Stop") cancelPendingRequest();
    else sendMessage();
  });
  elements.chatInput.addEventListener("input", () => {
    elements.chatInput.style.height = "auto";
    elements.chatInput.style.height = `${Math.min(elements.chatInput.scrollHeight, 100)}px`;
  });
  elements.chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      sendMessage();
    }
  });
}

window.addEventListener("DOMContentLoaded", () => {
  initialiseEvents();
  loadUploadedFiles();
});