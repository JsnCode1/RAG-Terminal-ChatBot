let documentLoaded = false;

// Load files on page load
async function loadUploadedFiles() {
  try {
    const response = await fetch("/files");
    const data = await response.json();
    displayFiles(data.files);
    if (data.files.length > 0) {
      documentLoaded = true;
    }
  } catch (error) {
    console.error("Error loading files:", error);
  }

  // Enables chat regardless of whether files are loaded
  document.getElementById("chatInput").disabled = false;
  document.getElementById("sendBtn").disabled = false;
}

function displayFiles(files) {
  const filesList = document.getElementById("filesList");

  if (files.length === 0) {
    filesList.innerHTML = '<div class="no-files">No files uploaded yet</div>';
    return;
  }

  filesList.innerHTML = files
    .map((file) => `<div class="file-badge">${file}</div>`)
    .join("");
}

// File input handler
document.getElementById("fileInput").addEventListener("change", function (e) {
  const fileName = e.target.files[0]?.name || "";
  document.getElementById("fileName").textContent =
    fileName || "No file selected";
  document.getElementById("uploadBtn").disabled = !fileName;
});

// Auto-resize textarea
document.getElementById("chatInput").addEventListener("input", function () {
  this.style.height = "auto";
  this.style.height = Math.min(this.scrollHeight, 100) + "px";
});

// Send message on Enter (without Shift)
document.getElementById("chatInput").addEventListener("keydown", function (e) {
  if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    sendMessage();
  }
});

async function uploadFile() {
  const fileInput = document.getElementById("fileInput");
  const file = fileInput.files[0];

  if (!file) {
    showStatus("Please select a file", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  const uploadBtn = document.getElementById("uploadBtn");
  const statusMsg = document.getElementById("statusMessage");

  uploadBtn.disabled = true;
  statusMsg.textContent = "Uploading and processing...";
  statusMsg.className = "status-message success";

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (response.ok) {
      showStatus(`${data.message} (${data.chunks} chunks created)`, "success");
      documentLoaded = true;
      document.getElementById("noDocuments").style.display = "none";
      document.getElementById("chatInput").disabled = false;
      document.getElementById("sendBtn").disabled = false;
      document.getElementById("fileInput").value = "";
      document.getElementById("fileName").textContent = "No file selected";
      loadUploadedFiles();
    } else {
      showStatus("Error uploading file", "error");
    }
  } catch (error) {
    showStatus(`Error: ${error.message}`, "error");
  } finally {
    uploadBtn.disabled = false;
  }
}

async function sendMessage() {
  const chatInput = document.getElementById("chatInput");
  const question = chatInput.value.trim();

  if (!question) return;

  const messagesDiv = document.getElementById("messages");

  // Add user message
  addMessage(question, "user");
  chatInput.value = "";
  chatInput.style.height = "auto";

  // Add loading indicator
  const loadingId = addLoadingMessage();

  try {
    const formData = new FormData();
    formData.append("question", question);

    const response = await fetch("/chat", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    // Remove loading message
    document.getElementById(loadingId).remove();

    if (response.ok) {
      addMessage(data.answer, "bot", data.sources);
    } else {
      addMessage(
        "Sorry, an error occurred while processing your question.",
        "bot",
      );
    }
  } catch (error) {
    document.getElementById(loadingId).remove();
    addMessage(`Error: ${error.message}`, "bot");
  }
}

function addMessage(text, sender, sources = []) {
  const messagesDiv = document.getElementById("messages");
  const messageEl = document.createElement("div");
  messageEl.className = `message ${sender}`;

  let html = `<div class="message-content">${escapeHtml(text)}`;

  if (sender === "bot" && sources && sources.length > 0) {
    html += '<div class="sources"><strong>Sources:</strong><br>';
    sources.forEach((source) => {
      html += `<span class="source-tag">${source.source} (p${source.page})</span>`;
    });
    html += "</div>";
  }

  html += "</div>";
  messageEl.innerHTML = html;
  messagesDiv.appendChild(messageEl);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function addLoadingMessage() {
  const messagesDiv = document.getElementById("messages");
  const messageEl = document.createElement("div");
  const loadingId = "loading-" + Date.now();
  messageEl.id = loadingId;
  messageEl.className = "message bot";
  messageEl.innerHTML = `
    <div class="message-content">
      <div class="loading">
        <div class="loading-dot"></div>
        <div class="loading-dot"></div>
        <div class="loading-dot"></div>
      </div>
    </div>
  `;
  messagesDiv.appendChild(messageEl);
  messagesDiv.scrollTop = messagesDiv.scrollHeight;
  return loadingId;
}

function showStatus(message, type) {
  const statusMsg = document.getElementById("statusMessage");
  statusMsg.textContent = message;
  statusMsg.className = `status-message ${type}`;
  setTimeout(() => {
    statusMsg.className = "status-message";
  }, 5000);
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

// Initialize
window.addEventListener("load", () => {
  console.log("App loaded");
  loadUploadedFiles();
});
