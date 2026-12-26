"""Grounded answer generation for the browser interface."""
import logging
import os

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a legal contract analyst answering questions about the documents the user uploaded.

How to answer:
1. Read the document metadata and the document excerpts supplied below before answering.
2. If the question is about the document as a whole (what it is, who the parties are, what it covers, how long it is), work it out from the title, headings, opening text and the clause structure you can see. Describe what the document actually is, even if no single sentence says "this is a ...". Never reply that the document type is unspecified when the excerpts let you describe its subject, purpose or structure.
3. If the excerpts genuinely do not contain the answer, say in one sentence what is missing, then give a short answer from general knowledge clearly labelled as general knowledge rather than document text. Never present general knowledge as if it came from the document.
4. If the question is unrelated to the documents, say so briefly and mention what the documents do cover.
5. Cite the exact clause ID and page whenever you rely on specific text. Never invent clauses, page numbers or quotes. Use plain English, stay concise, and do not give legal advice."""


def _format_documents(documents: list[dict] | None) -> str:
    """Render the uploaded-document metadata block (name, pages, clause count)."""
    if not documents:
        return ""
    lines = ["DOCUMENTS IN SCOPE:"]
    for doc in documents:
        name = doc.get("name") or "untitled document"
        pages = doc.get("pages") or 0
        clauses = doc.get("clauses") or 0
        lines.append(f"- {name} — {pages} page(s), {clauses} extracted clause(s)")
    return "\n".join(lines) + "\n\n"


def generate_answer(
    context_text: str,
    query: str,
    documents: list[dict] | None = None,
) -> str:
    """
    Answer `query` from `context_text`, with the uploaded-document metadata
    available so document-level questions ("what is this document?") can be
    answered from the title and structure instead of being refused.

    Args:
        context_text: formatted excerpts from context_builder.
        query:        the user's question.
        documents:    optional summaries: [{"name", "pages", "clauses"}].

    Raises:
        EnvironmentError: OPENAI_API_KEY is missing.
        ValueError:       price no context and no metadata to answer from.
        RuntimeError:     the model returned an empty answer.
    """
    import openai

    from src.utils.api_key import active_api_key

    api_key = active_api_key()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not configured. Add it to your .env file.")

    documents_block = _format_documents(documents)
    if not context_text.strip() and not documents_block:
        raise ValueError("There is no document text to answer from.")

    client = openai.OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{documents_block}{context_text}\n\n"
                    f"QUESTION: {query}\n\n"
                    "Answer the question using the documents above. If it asks what the "
                    "document is, describe it from the title, headings and structure."
                ),
            },
        ],
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "1024")),
    )
    answer = response.choices[0].message.content if response.choices else None
    if not answer:
        raise RuntimeError("The language model returned an empty answer.")
    return answer
