"use client";

import { use, useCallback, useEffect, useRef, useState } from "react";
import { browser } from "react-dom";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { streamAsk, type ChatMessage } from "@/lib/api";

interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
}

const STORAGE_KEY = "chat.conversations.v1";

function newId() {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.round(Math.random() * 1e9)}`;
}

function titleFrom(text: string) {
  const t = text.trim().replace(/\s+/g, " ");
  return t.length > 40 ? `${t.slice(0, 40)}…` : t || "New chat";
}

const EMPTY: ChatMessage[] = [];

function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Conversation[]) : [];
  } catch {
    return []; // storage unavailable or corrupt
  }
}

export default function Chat() {
  // Saved chats live in localStorage, so this component renders only in the browser.
  use(browser("Saved chats are stored in localStorage."));

  const [conversations, setConversations] = useState<Conversation[]>(loadConversations);
  const [activeId, setActiveId] = useState<string | null>(() => conversations[0]?.id ?? null);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const stickToBottom = useRef(true);

  const active = conversations.find((c) => c.id === activeId) ?? null;
  const messages = active?.messages ?? EMPTY;

  // Persist chats (skip while streaming to avoid writing on every token).
  useEffect(() => {
    if (streaming) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
    } catch {
      /* storage unavailable */
    }
  }, [conversations, streaming]);

  // Keep the view pinned to the bottom while new tokens arrive.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  // Auto-grow the textarea.
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`;
  }, [input]);

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const updateConversation = useCallback(
    (id: string, fn: (c: Conversation) => Conversation) =>
      setConversations((prev) => prev.map((c) => (c.id === id ? fn(c) : c))),
    [],
  );

  const send = async (suggested?: string) => {
    const text = (suggested ?? input).trim();
    if (!text || streaming) return;

    setError(null);
    if (suggested === undefined) setInput(""); // keep any draft when a chip is clicked
    stickToBottom.current = true;

    let id = activeId;
    const history: ChatMessage[] = [...messages, { role: "user", content: text }];

    if (!id || !active) {
      id = newId();
      const convo: Conversation = {
        id,
        title: titleFrom(text),
        messages: [...history, { role: "assistant", content: "" }],
      };
      setConversations((prev) => [convo, ...prev]);
      setActiveId(id);
    } else {
      updateConversation(id, (c) => ({
        ...c,
        messages: [...history, { role: "assistant", content: "" }],
      }));
      // Move the active chat to the top of the list.
      setConversations((prev) => {
        const cur = prev.find((c) => c.id === id);
        return cur ? [cur, ...prev.filter((c) => c.id !== id)] : prev;
      });
    }

    const convoId = id;
    const controller = new AbortController();
    abortRef.current = controller;
    setStreaming(true);

    const updateLast = (fn: (m: ChatMessage) => ChatMessage) =>
      updateConversation(convoId, (c) => {
        const msgs = c.messages.slice();
        msgs[msgs.length - 1] = fn(msgs[msgs.length - 1]);
        return { ...c, messages: msgs };
      });

    try {
      await streamAsk(
        history,
        {
          onAnswer: (token) => updateLast((m) => ({ ...m, content: m.content + token })),
          onFollowUps: (questions) => updateLast((m) => ({ ...m, followUps: questions })),
        },
        controller.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        setError((e as Error).message || "Something went wrong.");
        // Drop the empty assistant placeholder if nothing streamed.
        updateConversation(convoId, (c) => {
          const last = c.messages[c.messages.length - 1];
          return last?.role === "assistant" && !last.content
            ? { ...c, messages: c.messages.slice(0, -1) }
            : c;
        });
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      textareaRef.current?.focus();
    }
  };

  const stop = () => abortRef.current?.abort();

  const newChat = () => {
    if (streaming) stop();
    setActiveId(null);
    setError(null);
    setInput("");
    setSidebarOpen(false);
    textareaRef.current?.focus();
  };

  const selectChat = (id: string) => {
    if (streaming) stop();
    setActiveId(id);
    setError(null);
    setSidebarOpen(false);
  };

  const deleteChat = (id: string) => {
    if (streaming && id === activeId) stop();
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (id === activeId) setActiveId(null);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send();
    }
  };

  const composer = (
    <div className="mx-auto w-full max-w-3xl px-4">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
        className="flex items-end gap-2 rounded-[28px] bg-composer px-4 py-2.5 shadow-sm ring-1 ring-white/5"
      >
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
          autoFocus
          placeholder="Ask anything"
          aria-label="Message"
          className="max-h-[200px] flex-1 resize-none bg-transparent py-1.5 text-[15px] leading-6 text-white outline-none placeholder:text-neutral-400"
        />
        {streaming ? (
          <button
            type="button"
            onClick={stop}
            aria-label="Stop generating"
            className="mb-0.5 grid size-9 shrink-0 place-items-center rounded-full bg-white text-black hover:bg-neutral-200"
          >
            <span className="size-3 rounded-[2px] bg-black" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!input.trim()}
            aria-label="Send message"
            className="mb-0.5 grid size-9 shrink-0 place-items-center rounded-full bg-white text-black hover:bg-neutral-200 disabled:bg-neutral-600 disabled:text-neutral-400"
          >
            <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 19V5M5 12l7-7 7 7" />
            </svg>
          </button>
        )}
      </form>
    </div>
  );

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-main text-neutral-100">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-20 bg-black/50 md:hidden" onClick={() => setSidebarOpen(false)} />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 flex w-64 flex-col bg-sidebar transition-transform md:static md:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="p-2">
          <button
            onClick={newChat}
            className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm hover:bg-white/10"
          >
            <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z" />
            </svg>
            New chat
          </button>
        </div>
        <div className="px-3 pb-1 pt-3 text-xs font-medium text-neutral-400">Chats</div>
        <nav className="flex-1 overflow-y-auto px-2 pb-4">
          {conversations.length === 0 && (
            <p className="px-3 py-2 text-sm text-neutral-500">No chats yet</p>
          )}
          {conversations.map((c) => (
            <div
              key={c.id}
              className={`group flex items-center rounded-lg ${
                c.id === activeId ? "bg-white/10" : "hover:bg-white/5"
              }`}
            >
              <button
                onClick={() => selectChat(c.id)}
                className="min-w-0 flex-1 truncate px-3 py-2 text-left text-sm"
                title={c.title}
              >
                {c.title}
              </button>
              <button
                onClick={() => deleteChat(c.id)}
                aria-label={`Delete chat ${c.title}`}
                className="mr-1 rounded p-1 text-neutral-400 opacity-0 hover:text-white group-hover:opacity-100 focus:opacity-100"
              >
                <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                  <path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14" />
                </svg>
              </button>
            </div>
          ))}
        </nav>
      </aside>

      {/* Main */}
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-2 px-3">
          <button
            onClick={() => setSidebarOpen(true)}
            aria-label="Open sidebar"
            className="rounded-lg p-2 hover:bg-white/10 md:hidden"
          >
            <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M4 7h16M4 12h16M4 17h16" />
            </svg>
          </button>
          <span className="text-lg font-medium">Chat</span>
        </header>

        {messages.length === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-8 pb-24">
            <h1 className="px-4 text-center text-3xl font-medium">How can I help you today?</h1>
            {composer}
            {error && <p className="px-4 text-sm text-red-400">{error}</p>}
          </div>
        ) : (
          <>
            <div ref={scrollRef} onScroll={onScroll} className="flex-1 overflow-y-auto">
              <div className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-6">
                {messages.map((m, i) => (
                  <MessageRow
                    key={i}
                    message={m}
                    pending={streaming && i === messages.length - 1 && m.role === "assistant"}
                    // Suggestions only make sense under the latest reply.
                    onFollowUp={!streaming && i === messages.length - 1 ? send : undefined}
                  />
                ))}
                {error && (
                  <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">
                    {error}
                  </div>
                )}
              </div>
            </div>
            <div className="shrink-0 pb-3 pt-2">
              {composer}
              <p className="mt-2 text-center text-xs text-neutral-500">
                AI can make mistakes. Check important info.
              </p>
            </div>
          </>
        )}
      </main>
    </div>
  );
}

function MessageRow({
  message,
  pending,
  onFollowUp,
}: {
  message: ChatMessage;
  pending: boolean;
  onFollowUp?: (question: string) => void;
}) {
  const [copied, setCopied] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] whitespace-pre-wrap break-words rounded-3xl bg-composer px-5 py-2.5 text-[15px] leading-7">
          {message.content}
        </div>
      </div>
    );
  }

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };

  return (
    <div className="group">
      {pending && !message.content ? (
        <span className="inline-block size-3 animate-pulse rounded-full bg-white" aria-label="Thinking" />
      ) : (
        <div className="markdown text-[15px] leading-7">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
          {pending && <span className="ml-0.5 inline-block size-2.5 animate-pulse rounded-full bg-white align-middle" />}
        </div>
      )}
      {!pending && message.content && (
        <button
          onClick={copy}
          className="mt-1 rounded-md px-2 py-1 text-xs text-neutral-400 opacity-0 hover:bg-white/10 hover:text-white group-hover:opacity-100 focus:opacity-100"
        >
          {copied ? "Copied" : "Copy"}
        </button>
      )}
      {onFollowUp && message.followUps && message.followUps.length > 0 && (
        <div className="mt-3 flex flex-col items-start gap-2" aria-label="Suggested follow-up questions">
          {message.followUps.map((q) => (
            <button
              key={q}
              onClick={() => onFollowUp(q)}
              className="rounded-2xl border border-white/15 px-3.5 py-1.5 text-left text-sm text-neutral-200 hover:bg-white/10"
            >
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
