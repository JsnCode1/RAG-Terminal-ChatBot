import { askQuestion } from "./api.js";
import { elements } from "./dom.js";
import { state } from "./state.js";
import { addLoadingMessage, addMessage, removeLoadingMessage, setChatBusyState, showStatus } from "./ui.js";

export function cancelPendingRequest() {
  state.abortController?.abort();
  if (state.loadingMessageId) removeLoadingMessage(state.loadingMessageId);
  state.abortController = null;
  state.loadingMessageId = null;
  state.isAwaitingResponse = false;
  setChatBusyState(false);
}

export async function sendMessage() {
  const question = elements.chatInput.value.trim();
  if (!question) {
    if (state.isAwaitingResponse) {
      cancelPendingRequest();
      showStatus("Response canceled. You can send a new message.", "success");
    }
    return;
  }

  if (state.isAwaitingResponse) cancelPendingRequest();
  addMessage(question, "user");
  elements.chatInput.value = "";
  elements.chatInput.style.height = "auto";
  state.loadingMessageId = addLoadingMessage();
  state.isAwaitingResponse = true;
  setChatBusyState(true);

  const controller = new AbortController();
  state.abortController = controller;
  try {
    const { response, data } = await askQuestion(question, controller.signal);
    if (controller.signal.aborted) return;
    removeLoadingMessage(state.loadingMessageId);
    state.loadingMessageId = null;
    addMessage(response.ok ? data.answer : "Sorry, an error occurred while processing your question.", "bot", response.ok ? data.sources : []);
  } catch (error) {
    if (error.name !== "AbortError") addMessage(`Error: ${error.message}`, "bot");
  } finally {
    if (state.abortController === controller) {
      state.abortController = null;
      state.isAwaitingResponse = false;
      setChatBusyState(false);
    }
  }
}