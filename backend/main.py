import asyncio
import os
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)
import jiter
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful assistant.")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "40"))
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "8000"))
MAX_TOTAL_CHARS = int(os.getenv("MAX_TOTAL_CHARS", "32000"))
MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "1024"))
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
OPENAI_RETRY_BASE_SECONDS = float(os.getenv("OPENAI_RETRY_BASE_SECONDS", "0.5"))
OPENAI_RETRY_MAX_SECONDS = float(os.getenv("OPENAI_RETRY_MAX_SECONDS", "8"))

app = FastAPI(title="Chat API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    """Create the OpenAI client lazily so the server starts even without a key."""
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(
                status_code=500,
                detail="OPENAI_API_KEY is not set. Add it to the .env file and restart.",
            )
        # Retries are handled below so a dropped stream can be restarted
        # before any text is sent. The SDK's own retries would double that.
        _client = AsyncOpenAI(max_retries=0, timeout=OPENAI_TIMEOUT_SECONDS)
    return _client


def _retryable(exc: OpenAIError) -> bool:
    """Transient outages and rate limits. Unknown models and bad requests are not."""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code in {408, 409, 429, 500, 502, 503, 529}


def _retry_delay(exc: OpenAIError, attempt: int) -> float:
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            return min(float(header), OPENAI_RETRY_MAX_SECONDS)
        except ValueError:
            pass
    return min(OPENAI_RETRY_BASE_SECONDS * (2**attempt), OPENAI_RETRY_MAX_SECONDS)


def _delta_text(chunk) -> str | None:
    if chunk.choices and chunk.choices[0].delta.content:
        return chunk.choices[0].delta.content
    return None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class AskRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)
    model: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def cap_total_chars(self):
        total = sum(len(m.content) for m in self.messages)
        if total > MAX_TOTAL_CHARS:
            raise ValueError(f"messages exceed {MAX_TOTAL_CHARS} characters")
        return self


# --- Structured output: the schema the model must fill -----------------------
# Sent to OpenAI as a strict JSON schema, so the reply is guaranteed to be JSON
# of this shape. `answer` comes first so it streams before the follow-ups.
class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")  # strict mode needs additionalProperties: false

    answer: str = Field(description="The full reply to the user's latest message, in Markdown.")
    follow_up_questions: list[str] = Field(
        description="Exactly 3 short follow-up questions the user might ask next, "
        "written from the user's point of view."
    )


ASK_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "AskResponse",
        "strict": True,
        "schema": AskResponse.model_json_schema(),
    },
}


# --- Stream events: what /ask sends to the client, one JSON object per line ---
class AnswerDeltaEvent(BaseModel):
    type: Literal["answer_delta"] = "answer_delta"
    text: str


class FollowUpsEvent(BaseModel):
    type: Literal["follow_ups"] = "follow_ups"
    questions: list[str]


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    response: AskResponse


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


def ndjson(event: BaseModel) -> str:
    return event.model_dump_json() + "\n"


class AnswerParser:
    """Collects the raw JSON the model streams and extracts new `answer` text.

    Mid-stream the JSON is incomplete (e.g. `{"answer": "Hel`), so it is parsed
    in partial mode, which keeps the unfinished string.
    """

    def __init__(self) -> None:
        self.raw = ""
        self.sent = ""  # answer text already handed out

    def feed(self, text: str) -> str:
        self.raw += text
        try:
            partial = jiter.from_json(self.raw.encode(), partial_mode="trailing-strings")
        except ValueError:
            return ""
        answer = partial.get("answer") if isinstance(partial, dict) else None
        if not isinstance(answer, str) or not answer.startswith(self.sent):
            return ""
        new_text = answer[len(self.sent):]
        self.sent = answer
        return new_text


@app.get("/")
def hello():
    return {"message": "Hello, world!"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
async def ask(req: AskRequest):
    """Stream a structured reply (AskResponse) as newline-delimited JSON events.

    Events, one JSON object per line:
      {"type": "answer_delta", "text": "..."}       many, as the answer streams
      {"type": "follow_ups", "questions": [...]}    once, after the answer
      {"type": "done", "response": {...AskResponse}} once, the validated result
      {"type": "error", "message": "..."}           instead of the above, on failure
    """
    client = get_client()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        m.model_dump() for m in req.messages
    ]

    create_kwargs = {
        "model": req.model or OPENAI_MODEL,
        "messages": messages,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "response_format": ASK_RESPONSE_FORMAT,
        "stream": True,
    }

    class Reply:
        def __init__(self) -> None:
            self.parser = AnswerParser()
            self.refusal = ""
            self.finish_reason: str | None = None

        def feed(self, chunk) -> str:
            """Record one chunk; return any new answer text it produced."""
            if not chunk.choices:
                return ""
            choice = chunk.choices[0]
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
            if getattr(choice.delta, "refusal", None):
                self.refusal += choice.delta.refusal
            text = _delta_text(chunk)
            return self.parser.feed(text) if text else ""

    async def start_stream():
        """Open the stream, retrying only while no answer text has been produced."""
        last_error: OpenAIError | None = None
        for attempt in range(OPENAI_MAX_RETRIES + 1):
            reply = Reply()
            try:
                stream = await client.chat.completions.create(**create_kwargs)
                async for chunk in stream:
                    text = reply.feed(chunk)
                    if text:
                        return stream, reply, text
                return stream, reply, ""
            except OpenAIError as e:
                last_error = e
                if attempt >= OPENAI_MAX_RETRIES or not _retryable(e):
                    break
                await asyncio.sleep(_retry_delay(e, attempt))
        raise HTTPException(status_code=502, detail=f"OpenAI error: {last_error}")

    stream, reply, first = await start_stream()

    async def generate():
        if first:
            yield ndjson(AnswerDeltaEvent(text=first))
        try:
            async for chunk in stream:
                text = reply.feed(chunk)
                if text:
                    yield ndjson(AnswerDeltaEvent(text=text))
        except OpenAIError as e:
            # Text is already on the wire, so this can only be reported inline.
            yield ndjson(ErrorEvent(message=f"OpenAI error: {e}"))
            return

        if reply.refusal:
            yield ndjson(ErrorEvent(message=f"The model declined: {reply.refusal}"))
            return
        if reply.finish_reason == "length":
            yield ndjson(ErrorEvent(
                message="The reply was cut off at MAX_COMPLETION_TOKENS before it finished."
            ))
            return

        # Validate the complete JSON against the Pydantic model.
        try:
            result = AskResponse.model_validate_json(reply.parser.raw)
        except ValidationError as e:
            yield ndjson(ErrorEvent(message=f"The model's reply did not match the schema: {e}"))
            return

        # Flush any answer text the partial parser had not released yet.
        if result.answer.startswith(reply.parser.sent) and len(result.answer) > len(reply.parser.sent):
            yield ndjson(AnswerDeltaEvent(text=result.answer[len(reply.parser.sent):]))
        result.follow_up_questions = result.follow_up_questions[:3]
        yield ndjson(FollowUpsEvent(questions=result.follow_up_questions))
        yield ndjson(DoneEvent(response=result))

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
