"""
llm.py — LLM client using Groq's free API

Groq provides a completely free API with excellent models:
  • llama-3.1-8b-instant   — fast, 131K context (DEFAULT)
  • llama-3.3-70b-versatile — larger, better quality
  • mixtral-8x7b-32768     — MoE, strong reasoning
  • gemma2-9b-it            — Google Gemma

Sign up FREE at: https://console.groq.com → API Keys → Create
No credit card required. 14,400 free requests/day.

Usage:
    python main.py --pdf paper.pdf --token gsk_YOUR_GROQ_KEY
"""

from __future__ import annotations

import json
import re
import requests


# ── System prompts ────────────────────────────────────────────────────────────

EXTRACTION_SYSTEM = """\
You are an expert scientific paper analyser. Extract structured information from the provided paper text.
Return ONLY valid JSON matching the exact schema given. No markdown fences, no explanation, raw JSON only."""

CHAT_SYSTEM = """\
You are an epistemic research assistant specialising in scientific literature analysis.
You have access to retrieved context from academic papers, pre-annotated with epistemic stance.

EPISTEMIC MARKERS — use these inline in your response:
  [D] Definite claim   — stated with confidence (shows, demonstrates, achieves, proves, confirms)
  [S] Speculative claim — hedged/uncertain (may, might, could, suggest, propose, appear to, seem to)
  [G] Research gap     — explicitly or implicitly identified open question / future work
  [L] Limitation       — stated constraint, drawback, boundary condition of the work

RULES:
1. Place [D], [S], [G], [L] inline immediately before the relevant statement.
2. Ground every claim in the retrieved context. Do NOT hallucinate.
3. If context does not address the query, say so honestly.
4. When multiple papers are in context, compare across them when relevant.
5. Write in academic prose — flowing paragraphs, not bullet lists (unless comparing).
6. End EVERY response with exactly this line (no extra text after):
   Epistemic summary: [D]×N [S]×N [G]×N [L]×N
   (N = count of that tag you used; omit tags with count 0)"""

# ── JSON extraction schema ────────────────────────────────────────────────────

EXTRACTION_SCHEMA = """\
{
  "title": "string",
  "authors": ["string"],
  "year": 2024,
  "venue": "string",
  "summary": "3-4 sentence overview of the paper",
  "methodology": "string describing the approach",
  "datasets": ["string"],
  "keywords": ["string"],
  "claims": [
    {
      "text": "claim text",
      "type": "definite or speculative",
      "section": "Abstract|Introduction|Methods|Results|Discussion|Conclusion",
      "evidence": "short supporting evidence note"
    }
  ],
  "gaps": [
    {
      "text": "gap description",
      "kind": "explicit or implicit",
      "quote": "short direct quote if available, else empty string"
    }
  ],
  "limitations": [
    {
      "text": "limitation description",
      "section": "section name",
      "quote": "short direct quote if available, else empty string"
    }
  ],
  "hedge_markers": ["list of distinct hedge cues found in the paper"]
}"""


# ── LLM client class ──────────────────────────────────────────────────────────

class LLMClient:
    """
    Calls Groq's free OpenAI-compatible API for extraction and epistemic chat.
    No local model, no GPU needed — runs entirely on Groq's cloud.

    Args:
        token: Groq API key (free — get at console.groq.com → API Keys)
        model: Groq model ID (default: llama-3.1-8b-instant)
    """

    GROQ_URL      = "https://api.groq.com/openai/v1/chat/completions"
    DEFAULT_MODEL  = "llama-3.3-70b-versatile"  # best quality on free Groq tier

    def __init__(self, token: str, model: str = DEFAULT_MODEL):
        self.model  = model
        self._token = token
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
        }

    # ── Extraction ────────────────────────────────────────────────────────────

    def extract_from_text(self, paper_text: str, filename: str) -> dict:
        """
        Send paper text to Groq LLM and extract structured JSON.
        Groq free tier: llama-3.3-70b has 12K TPM.
        We send ~1200 words (~4800 tokens with overhead) to stay well under limit.
        """
        truncated = self._truncate_text(paper_text, max_words=1200)

        user_prompt = (
            f'Analyse this academic paper ("{filename}") and extract structured information.\n'
            f"Return ONLY raw JSON matching this schema exactly:\n\n{EXTRACTION_SCHEMA}\n\n"
            "Rules for claim type:\n"
            '  "definite" = stated with confidence (shows, demonstrates, achieves, proves, confirms)\n'
            '  "speculative" = hedged (may, might, could, suggest, propose, appear, believe, future work)\n'
            "Maximum: 5 claims, 4 gaps, 4 limitations. Keep all text fields SHORT (under 20 words each).\n\n"
            f"PAPER TEXT:\n{truncated}"
        )

        raw = self._call([
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user",   "content": user_prompt},
        ], max_tokens=1500, temperature=0.1)

        return self._parse_json(raw, filename)

    # ── Epistemic chat ────────────────────────────────────────────────────────

    def epistemic_chat(
        self,
        query: str,
        chunks: list,
        summary: str,
        history: list[dict],
    ) -> str:
        """
        Multi-turn RAG chat. History is list of {'user': str, 'assistant': str}.
        """
        context = self._format_context(chunks)
        user_content = (
            f"KNOWLEDGE BASE SUMMARY:\n{summary}\n\n"
            f"RETRIEVED CONTEXT (with epistemic annotations):\n{context}\n\n"
            f"USER QUERY: {query}"
        )

        messages = [{"role": "system", "content": CHAT_SYSTEM}]
        for turn in history[-4:]:
            messages.append({"role": "user",      "content": turn["user"]})
            messages.append({"role": "assistant",  "content": turn["assistant"]})
        messages.append({"role": "user", "content": user_content})

        return self._call(messages, max_tokens=1024, temperature=0.3)

    # ── Core HTTP call ────────────────────────────────────────────────────────

    def _call(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        import time, re as _re
        payload = {
            "model":       self.model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": temperature,
        }
        for attempt in range(3):
            resp = requests.post(self.GROQ_URL, headers=self._headers, json=payload, timeout=60)
            if resp.ok:
                return resp.json()["choices"][0]["message"]["content"] or ""
            if resp.status_code == 429:
                # Parse wait time from Groq error ("Please try again in Xs")
                body = resp.text
                m = _re.search(r"try again in ([\d.]+)s", body)
                wait = float(m.group(1)) + 2 if m else 20
                print(f"\n  [rate limit] waiting {wait:.0f}s before retry ({attempt+1}/3)...", end=" ", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")
        raise RuntimeError("Groq API: max retries exceeded (rate limit).")

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _format_context(chunks: list) -> str:
        lines = []
        for i, c in enumerate(chunks, start=1):
            tag   = {"definite": "[D]", "speculative": "[S]"}.get(c.epistemic_type, "[N]")
            score = getattr(c, "score", 0.0)
            lines.append(
                f"[CHUNK {i}] {tag} ({c.doc_title} — {c.section}) Score: {score:.3f}\n{c.text}"
            )
        return "\n\n---\n\n".join(lines)

    @staticmethod
    def _truncate_text(text: str, max_words: int) -> str:
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words]) + "\n[... truncated for context window ...]"

    @staticmethod
    def _parse_json(raw: str, filename: str) -> dict:
        """Strip markdown fences and parse JSON. Falls back gracefully."""
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$",           "", cleaned).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass

        print(f"[LLM] JSON parse failed for {filename}. Raw: {raw[:200]}")
        return {
            "title": filename, "authors": [], "year": None, "venue": "",
            "summary": "Extraction failed.", "methodology": "",
            "datasets": [], "keywords": [], "claims": [],
            "gaps": [], "limitations": [], "hedge_markers": [],
        }
