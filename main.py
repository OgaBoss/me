from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable
from dotenv import load_dotenv
import gradio as gr
from openai import OpenAI
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv(override=True)

class Evaluation(BaseModel):
    """
    Structured output from the evaluator model.

    Using a boolean here avoids ambiguous truthiness (e.g., "yes"/"no"/"true"/"false").
    """
    is_acceptable: bool = Field(..., description="Whether the latest agent reply is acceptable.")
    feedback: str = Field(..., description="Reason + suggestions if the reply is rejected.")


class Me:
    """
    A small chat agent that:
      1) answers as 'self.name' using an OpenAI model
      2) sends the answer to a second model for quality evaluation
      3) optionally retries once using evaluator feedback

    Notes:
      - Gradio can pass history in different formats; we normalize it.
      - We keep all external I/O (PDF/text reading) in __init__ so chat is fast.
    """

    # Model names as constants make it easy to change later.
    ANSWER_MODEL = "gpt-4o-mini"
    EVALUATOR_MODEL = "gemini-2.5-flash"

    def __init__(
        self,
        *,
        name: str = "Adebayo Damilola",
        profile_pdf_path: str | Path = "me/Profile.pdf",
        summary_path: str | Path = "me/summary.txt",
        google_api_key_env: str = "GOOGLE_API_KEY",
    ) -> None:
        self.name = name

        self.profile_pdf_path = Path(profile_pdf_path)
        self.summary_path = Path(summary_path)
        self.google_api_key_env = google_api_key_env

        # Load context once. This avoids re-reading files every message.
        self.linkedin_text = self._read_pdf_text(self.profile_pdf_path)
        self.summary_text = self._read_text_file(self.summary_path)

        # Create API clients once and reuse (less overhead + fewer surprises).
        self._openai_client = OpenAI()

        google_key = os.getenv(self.google_api_key_env)
        if not google_key:
            # Keep the error actionable but do NOT print actual secrets.
            raise RuntimeError(
                f"Missing environment variable {self.google_api_key_env} for evaluator client."
            )

        # Gemini via OpenAI-compatible endpoint
        self._gemini_client = OpenAI(
            api_key=google_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    # -------------------------
    # File/content loading
    # -------------------------

    def _read_pdf_text(self, pdf_path: Path) -> str:
        """Extract all text from a PDF file into one string."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"Profile PDF not found at: {pdf_path}")

        reader = PdfReader(str(pdf_path))
        chunks: list[str] = []

        for page in reader.pages:
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                chunks.append(text)

        return "\n".join(chunks)

    def _read_text_file(self, file_path: Path) -> str:
        """Read a UTF-8 text file."""
        if not file_path.exists():
            raise FileNotFoundError(f"Summary text not found at: {file_path}")
        return file_path.read_text(encoding="utf-8")

    # -------------------------
    # Prompt builders
    # -------------------------

    def system_prompt(self) -> str:
        """
        System prompt for the answering model.
        Keep it stable and deterministic: build from the loaded summary/linkedin text.
        """
        prompt = (
            f"You are acting as {self.name}. You are answering questions on {self.name}'s website, "
            f"particularly questions related to {self.name}'s career, background, skills and experience. "
            f"Your responsibility is to represent {self.name} for interactions on the website as faithfully as possible. "
            f"You are given a summary of {self.name}'s background and LinkedIn profile which you can use to answer questions. "
            f"Be professional and engaging, as if talking to a potential client or future employer who came across the website. "
            f"If you don't know the answer, say so."
        )

        prompt += (
            f"\n\n## Summary:\n{self.summary_text}\n\n"
            f"## LinkedIn Profile:\n{self.linkedin_text}\n\n"
            f"With this context, please chat with the user, always staying in character as {self.name}."
        )
        return prompt

    def evaluator_system_prompt(self) -> str:
        """
        System prompt for the evaluator model.
        It receives the same context and judges the latest agent response quality.
        """
        prompt = (
            "You are an evaluator that decides whether a response to a question is acceptable. "
            "You are provided with a conversation between a User and an Agent. "
            "Your task is to decide whether the Agent's latest response is acceptable quality. "
            f"The Agent is playing the role of {self.name} and is representing {self.name} on their website. "
            "The Agent has been instructed to be professional and engaging, as if talking to a potential client "
            "or future employer who came across the website. "
            f"The Agent has been provided with context on {self.name} in the form of their summary and LinkedIn details. "
            "Here's the information:"
        )

        prompt += (
            f"\n\n## Summary:\n{self.summary_text}\n\n"
            f"## LinkedIn Profile:\n{self.linkedin_text}\n\n"
            "With this context, evaluate the latest response. "
            "Return JSON with fields: is_acceptable (boolean) and feedback (string)."
        )
        return prompt

    def evaluator_user_prompt(self, *, reply: str, message: str, history: list[dict[str, str]]) -> str:
        """
        User prompt sent to evaluator. We pass the normalized history to keep formatting consistent.
        """
        user_prompt = "Here's the conversation between the User and the Agent:\n\n"
        user_prompt += f"{history}\n\n"
        user_prompt += "Here's the latest message from the User:\n\n"
        user_prompt += f"{message}\n\n"
        user_prompt += "Here's the latest response from the Agent:\n\n"
        user_prompt += f"{reply}\n\n"
        user_prompt += "Please evaluate the response, replying in the requested JSON format."
        return user_prompt

    # -------------------------
    # History normalization (Gradio)
    # -------------------------

    def _normalize_history(self, history: Any) -> list[dict[str, str]]:
        """
        Gradio history may be:
          - list[dict] with keys {"role","content"} (type="messages")
          - list[tuple[user, assistant]] for older formats

        Normalize to: list[{"role": "...", "content": "..."}]
        """
        if not history:
            return []

        first = history[0]
        if isinstance(first, dict):
            # Defensive copy with only expected keys.
            normalized: list[dict[str, str]] = []
            for h in history:
                normalized.append({"role": str(h.get("role", "")), "content": str(h.get("content", ""))})
            return normalized

        # Assume tuple pairs: [(user, assistant), ...]
        normalized_pairs: list[dict[str, str]] = []
        for user_msg, assistant_msg in history:
            if user_msg is not None:
                normalized_pairs.append({"role": "user", "content": str(user_msg)})
            if assistant_msg is not None:
                normalized_pairs.append({"role": "assistant", "content": str(assistant_msg)})
        return normalized_pairs

    # -------------------------
    # Core LLM calls
    # -------------------------

    def _answer(self, *, message: str, history_msgs: list[dict[str, str]]) -> str:
        """Call the answering model and return plain text reply."""
        messages = [{"role": "system", "content": self.system_prompt()}] + history_msgs + [
            {"role": "user", "content": message}
        ]
        response = self._openai_client.chat.completions.create(model=self.ANSWER_MODEL, messages=messages)
        return response.choices[0].message.content or ""

    def evaluate(self, *, reply: str, message: str, history_msgs: list[dict[str, str]]) -> Evaluation:
        """Ask the evaluator model to judge the reply."""
        eval_messages = [
            {"role": "system", "content": self.evaluator_system_prompt()},
            {"role": "user", "content": self.evaluator_user_prompt(reply=reply, message=message, history=history_msgs)},
        ]

        # parse() gives you a typed Pydantic model when the provider supports it.
        response = self._gemini_client.beta.chat.completions.parse(
            model=self.EVALUATOR_MODEL,
            messages=eval_messages,
            response_format=Evaluation,
        )

        parsed = response.choices[0].message.parsed
        if parsed is None:
            # Fallback: if parsing fails, treat as unacceptable and request manual inspection.
            return Evaluation(is_acceptable=False, feedback="Evaluator output could not be parsed.")
        return parsed

    def rerun(self, *, message: str, history_msgs: list[dict[str, str]], previous_reply: str, feedback: str) -> str:
        """
        Retry once with evaluator feedback.
        We explicitly instruct the model to correct issues and avoid repeating the rejected answer.
        """
        updated_system_prompt = self.system_prompt()
        updated_system_prompt += (
            "\n\n## Previous answer rejected\n"
            "Quality control rejected your previous response.\n\n"
            "## Your attempted answer:\n"
            f"{previous_reply}\n\n"
            "## Reason for rejection:\n"
            f"{feedback}\n\n"
            "Write a corrected answer now. Do not mention the evaluator or this rubric."
        )

        messages = [{"role": "system", "content": updated_system_prompt}] + history_msgs + [
            {"role": "user", "content": message}
        ]
        response = self._openai_client.chat.completions.create(model=self.ANSWER_MODEL, messages=messages)
        return response.choices[0].message.content or ""

    # -------------------------
    # Gradio entrypoint
    # -------------------------

    def chat(self, message: str, history: Any) -> str:
        """
        Gradio callback.
        Returns the final user-visible reply, with optional debug/status appended.
        """
        status_lines: list[str] = []

        history_msgs = self._normalize_history(history)

        reply = self._answer(message=message, history_msgs=history_msgs)
        evaluation = self.evaluate(reply=reply, message=message, history_msgs=history_msgs)

        if evaluation.is_acceptable:
            status_lines.append("Passed evaluation — returning reply")
        else:
            status_lines.append("Failed evaluation — retrying once")
            status_lines.append(f"Evaluator feedback: {evaluation.feedback}")
            reply = self.rerun(
                message=message,
                history_msgs=history_msgs,
                previous_reply=reply,
                feedback=evaluation.feedback,
            )

        # Keep debug info clearly separated.
        if status_lines:
            reply = (
                f"{reply}\n\n---\n\n"
                "**Debug / status**\n\n"
                "```text\n"
                + "\n".join(status_lines)
                + "\n```"
            )

        return reply


# ... existing code ...
if __name__ == "__main__":
    me = Me()
    # IMPORTANT: pass the function itself, not the result of calling it.
    gr.ChatInterface(fn=me.chat).launch(share=True, debug=True)
