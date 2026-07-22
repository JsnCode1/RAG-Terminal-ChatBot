import { getFiles, uploadDocument } from "./api.js";
import { elements } from "./dom.js";
import { displayFiles, showStatus } from "./ui.js";

export async function loadUploadedFiles() {
  try {
    const { data } = await getFiles();
    displayFiles(data.files);
  } catch (error) {
    console.error("Error loading files:", error);
  }
  elements.chatInput.disabled = false;
  elements.sendBtn.disabled = false;
}

export async function uploadFile() {
  const file = elements.fileInput.files[0];
  if (!file) {
    showStatus("Please select a file", "error");
    return;
  }

  elements.uploadBtn.disabled = true;
  showStatus("Uploading and processing...", "success");
  try {
    const { response, data } = await uploadDocument(file);
    if (!response.ok) throw new Error(data.detail || "Error uploading file");
    showStatus(`${data.message} (${data.chunks} chunks created)`, "success");
    elements.noDocuments.style.display = "none";
    elements.fileInput.value = "";
    elements.fileName.textContent = "No file selected";
    await loadUploadedFiles();
  } catch (error) {
    showStatus(`Error: ${error.message}`, "error");
  } finally {
    elements.uploadBtn.disabled = false;
  }
}