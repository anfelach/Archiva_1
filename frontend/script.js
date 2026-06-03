const API_URL = "http://127.0.0.1:5001/analyze";
const RESET_URL = "http://127.0.0.1:5001/reset";

let conversationHistory = [];

const consultationForm = document.getElementById("consultationForm");
const queryInput = document.getElementById("queryInput");
const errorMessage = document.getElementById("errorMessage");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusText = document.getElementById("statusText");
const chatBox = document.getElementById("chatBox");

function addMessage(text, sender, isTyping = false) {
  if (!chatBox) return null;

  const msg = document.createElement("div");
  msg.className = "message " + sender;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (isTyping) {
    const typing = document.createElement("div");
    typing.className = "typing-bubble";
    typing.innerHTML = `
      <span class="typing-dot"></span>
      <span class="typing-dot"></span>
      <span class="typing-dot"></span>
    `;
    bubble.appendChild(typing);
  } else {
    bubble.textContent = text;
  }

  msg.appendChild(bubble);
  chatBox.appendChild(msg);
  chatBox.scrollTop = chatBox.scrollHeight;

  return msg;
}

if (consultationForm) {
  consultationForm.addEventListener("submit", async function (e) {
    e.preventDefault();

    const query = queryInput.value.trim();

    if (!query) {
      if (errorMessage) {
        errorMessage.textContent = "Please enter a question.";
      }
      return;
    }

    if (errorMessage) {
      errorMessage.textContent = "";
    }

    addMessage(query, "user");
    queryInput.value = "";

    if (analyzeBtn) {
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = "...";
    }

    if (statusText) {
      statusText.textContent = "Routing query, retrieving evidence, and generating response...";
    }

    const typingMessage = addMessage("", "assistant", true);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: query, history: conversationHistory })
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Backend request failed.");
      }

      if (typingMessage && typingMessage.parentNode) {
        typingMessage.parentNode.removeChild(typingMessage);
      }

      if (data.history) {
        conversationHistory = data.history;
      }

      addMessage(data.answer || "No response received.", "assistant");

      if (statusText) {
        statusText.textContent = "AI response generated successfully.";
      }

    } catch (error) {
      console.error(error);

      if (typingMessage && typingMessage.parentNode) {
        typingMessage.parentNode.removeChild(typingMessage);
      }

      addMessage("Something went wrong while contacting the AI backend.", "assistant");

      if (statusText) {
        statusText.textContent = "System error. Please try again.";
      }
    } finally {
      if (analyzeBtn) {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "➜";
      }
    }
  });
}