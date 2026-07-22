async function request(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  return { response, data };
}

export function getFiles() {
  return request("/files");
}

export function uploadDocument(file) {
  const body = new FormData();
  body.append("file", file);
  return request("/upload", { method: "POST", body });
}

export function askQuestion(question, signal) {
  const body = new FormData();
  body.append("question", question);
  return request("/chat", { method: "POST", body, signal });
}
