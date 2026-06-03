const BACKEND_URL = "http://127.0.0.1:5001";

function formatResponse(text: string): string {
  // Extract the follow-up question and disclaimer so we can reorder them
  const followUpMatch = text.match(/To help me better understand your situation:[^\n]+/);
  const followUp = followUpMatch ? followUpMatch[0] : null;

  // Remove the follow-up from wherever it is now
  if (followUp) {
    text = text.replace(followUp, "").trim();
  }

  let formatted = text
    // Convert "--- Section Title ---" into ## markdown headers
    .replace(/---\s*([^-\n]+?)\s*---/g, "\n\n## $1\n\n")
    // Convert inline bold headers like "**Key Findings**" alone on a line into ## headers
    .replace(/^\*\*([^*]+)\*\*\s*$/gm, "## $1")
    // Ensure each reference [n] starts on its own line
    .replace(/(\S)\s*(\[\d+\]\s+(?:https?|[A-Z]))/g, "$1\n\n$2")
    // Convert bare URLs to clickable markdown links
    .replace(/(^|[\s(])(https?:\/\/[^\s)]+)/g, "$1[$2]($2)")
    // Style disclaimer sentences as blockquotes
    .replace(
      /^(This information is (educational|for informational)[^.\n]*\.)\s*$/gim,
      "\n> 📋 *$1*\n"
    )
    .replace(
      /^(This information is not a substitute[^.\n]*\.)\s*$/gim,
      "\n> 📋 *$1*\n"
    )
    // Clean up excessive blank lines (3+ → 2)
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  // Re-append the follow-up question at the very end (before disclaimer if possible)
  if (followUp) {
    // Put it before the disclaimer blockquote if one exists
    if (formatted.includes("> 📋")) {
      formatted = formatted.replace(/(>\s*📋)/, `\n\n${followUp}\n\n$1`);
    } else {
      formatted = formatted + `\n\n${followUp}`;
    }
  }

  return formatted;
}

export async function getHealthResponse(
  userMessage: string,
  history: { role: string; content: string }[] = []
): Promise<string> {
  const response = await fetch(`${BACKEND_URL}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({ question: userMessage, history }),
  });

  if (!response.ok) {
    throw new Error(`Backend error: ${response.status}`);
  }

  const data = await response.json();

  if (data.error) {
    throw new Error(data.error);
  }

  let text = data.answer || "";
  text = formatResponse(text);

  if (data.escalated) {
    text =
      "> ⚠️ **This situation may require immediate medical attention. Please contact a healthcare professional or emergency services.**\n\n" +
      text;
  }

  return text;
}

export async function resetConversation(): Promise<void> {
  await fetch(`${BACKEND_URL}/reset`, {
    method: "POST",
    credentials: "include",
  });
}
