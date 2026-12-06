export type Role = "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
  /** Suggested next questions (assistant messages only). */
  followUps?: string[];
}

/** The structured reply the backend validates with its `AskResponse` Pydantic model. */
export interface AskResponse {
  answer: string;
  follow_up_questions: string[];
}

/** One line of the /ask NDJSON stream; mirrors the backend's event models. */
export type StreamEvent =
  | { type: "answer_delta"; text: string }
  | { type: "follow_ups"; questions: string[] }
  | { type: "done"; response: AskResponse; tokens_used: number | null; cost_usd: number | null }
  | { type: "error"; message: string };

export interface StreamHandlers {
  onAnswer: (text: string) => void;
  onFollowUps?: (questions: string[]) => void;
}

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

/**
 * POST the conversation to the FastAPI /ask endpoint and dispatch each streamed
 * event. Resolves with the validated AskResponse; throws on an error event.
 */
export async function streamAsk(
  messages: ChatMessage[],
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<AskResponse | null> {
  const res = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    // Only role and content go to the model; follow-ups are UI-only.
    body: JSON.stringify({ messages: messages.map(({ role, content }) => ({ role, content })) }),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") detail = data.detail;
      else if (Array.isArray(data?.detail) && data.detail[0]?.msg) detail = data.detail[0].msg;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }

  let result: AskResponse | null = null;
  const handleLine = (line: string) => {
    if (!line.trim()) return;
    const event = JSON.parse(line) as StreamEvent;
    switch (event.type) {
      case "answer_delta":
        handlers.onAnswer(event.text);
        break;
      case "follow_ups":
        handlers.onFollowUps?.(event.questions);
        break;
      case "done":
        result = event.response;
        break;
      case "error":
        throw new Error(event.message);
    }
  };

  // Read the body as NDJSON: split on newlines, keep any partial last line.
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    lines.forEach(handleLine);
  }
  buffer += decoder.decode();
  handleLine(buffer);
  return result;
}
