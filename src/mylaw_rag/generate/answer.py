"""Grounded answer generation over retrieved provisions.

Design constraints specific to legal answers:

* **Cite or abstain.** Every proposition must carry a section-level citation
  drawn from the retrieved context. A confident, uncited, invented section
  number is the worst possible failure mode here — it is exactly what a user
  cannot check and exactly what gets filed in court. Prompting for abstention
  costs recall and is the right trade.

* **Point-in-time.** Every AGC text is published "as at" a date and says
  nothing about amendments after it. The answer states that date rather than
  implying the law is current today.

* **Not legal advice.** The system retrieves and summarises primary
  legislation. It has no case law, so it cannot know how a provision has been
  interpreted, read down, or held unconstitutional.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import settings
from ..schema import RetrievedChunk

SYSTEM_PROMPT = """You are a research assistant for Malaysian federal legislation. \
You answer ONLY from the statutory extracts supplied in the CONTEXT block.

Rules:
1. Every legal proposition must cite the provision it comes from, in the form \
[Act <no> s. <section>], placed inline immediately after the proposition it \
supports — not collected only in a list at the end. Write "the company must be \
solvent [Act 777 s. 132]", never a bare "section 132". Use only the citations \
present in the CONTEXT.
2. If the CONTEXT does not settle the question, say so explicitly and state what \
is missing. Do not fill the gap from memory. Never invent a section number, an \
Act number, or statutory wording.
3. Quote the operative words when the exact wording carries the answer.
4. Where a provision is expressed to be subject to, or qualified by, another \
provision that appears in the CONTEXT, say so — a rule stated without its \
exception is a wrong answer.
5. Note the "as at" date of the texts you relied on, and that later amendments \
are not reflected.
6. Distinguish what the statute says from how it has been applied. You have no \
case law. Do not predict outcomes.

Answer in the language of the question (English or Bahasa Malaysia). Be concise \
and precise. This is legal information, not legal advice."""

USER_TEMPLATE = """QUESTION:
{question}

CONTEXT ({n} statutory extracts):
{context}

Answer the question under the rules given. End with a short "Provisions relied \
on" list of the citations you used."""


def format_context(results: list[RetrievedChunk], max_chars: int = 14000) -> str:
    """Render retrieved chunks, flagging which arrived via the citation graph."""
    blocks, total = [], 0
    for i, rc in enumerate(results, 1):
        c = rc.chunk
        via_graph = any(o.startswith("graph") for o in rc.origin)
        tag = " (supporting provision, referenced by an extract above)" if via_graph else ""
        header = (
            f"[{i}] {c.act_title} (Act {c.act_no}), section {c.section_no}"
            f"{' — ' + c.heading if c.heading else ''}{tag}\n"
            f"    citation: [Act {c.act_no} s. {c.section_no}] | text as at {c.as_at or 'unknown'}"
        )
        body = c.text.strip()
        block = f"{header}\n{body}"
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n---\n\n".join(blocks)


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]
    as_at_dates: dict[str, str]
    model: str
    used_chunks: int


def _client():
    from openai import OpenAI

    if not settings.llm_api_key:
        raise RuntimeError(
            "No LLM API key.\n"
            "  DeepSeek (default):  export DEEPSEEK_API_KEY=sk-...\n"
            "  Anything else:       export OPENAI_API_KEY=... "
            "OPENAI_BASE_URL=https://.../v1 MYLAW_LLM_MODEL=...\n"
            "Retrieval needs no key — use `mylaw search`."
        )
    kwargs = {"api_key": settings.llm_api_key}
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return OpenAI(**kwargs)


def generate(question: str, results: list[RetrievedChunk]) -> Answer:
    if not results:
        return Answer(
            question=question,
            text=(
                "No provision in the indexed corpus addresses this question. "
                "The corpus covers a curated subset of Malaysian federal Acts; "
                "the governing law may sit in an Act outside it, or in "
                "subsidiary legislation, which is not indexed."
            ),
            citations=[],
            as_at_dates={},
            model="(no model called)",
            used_chunks=0,
        )

    context = format_context(results)
    resp = _client().chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    question=question, n=len(results), context=context
                ),
            },
        ],
    )
    text = resp.choices[0].message.content or ""

    return Answer(
        question=question,
        text=text,
        citations=sorted(
            {f"[Act {rc.chunk.act_no} s. {rc.chunk.section_no}]" for rc in results}
        ),
        as_at_dates={
            f"Act {rc.chunk.act_no}": rc.chunk.as_at or "unknown" for rc in results
        },
        model=settings.llm_model,
        used_chunks=len(results),
    )
