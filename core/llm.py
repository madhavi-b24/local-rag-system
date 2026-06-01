import re
from functools import lru_cache

from utils.helpers import build_cited_context
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

GENERATION_MODEL = (
    "google/flan-t5-small"
)
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 160
MIN_ANSWER_CHARS = 30
NOT_PRESENT_ANSWER = "The answer is not present in the uploaded documents."
BLOCKED_ANSWER_PATTERNS = [
    r"\beasy\s+direct\s+table\s+lookup\b",
    r"\bchunk\s+\d+\b",
    r"\bquestion\s+id\b",
    r"\b[emh]\d+\b",
    r"\bsource\s+\d+\s*:",
    r"\bpage\s+\d+\b",
    r"\bhop\s+type\b",
    r"\bretrieval\b",
    r"\bmetadata\b",
    r"\bbenchmark\b",
]

# =========================
# Load Generator
# =========================

@lru_cache(maxsize=1)
def get_generator():

    tokenizer = (
        AutoTokenizer.from_pretrained(
            GENERATION_MODEL
        )
    )

    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            GENERATION_MODEL
        )
    )

    return tokenizer, model

# =========================
# Build Prompt
# =========================

def build_prompt(
    question,
    retrieved_docs,
):

    context = build_cited_context(
        retrieved_docs
    )

    if not context:
        context = "No supporting evidence was provided."

    return f"""
You are an answer extraction system.
Use only the evidence text below.
Return the factual answer directly and concisely.
Extract values, names, dates, counts, statuses, or requirements from the evidence when present.
Prefer explicit values after labels like "Answer:", "Final Answer:", or "Result:".
Add citations after factual sentences using only bracket citations like [Source 1].
Do not repeat the question.
Do not mention benchmark labels such as E1, E2, M1, H1.
Do not mention Hop Type, chunk labels, question IDs, retrieval metadata, page metadata, or table lookup labels.
Do not output "Easy Direct table lookup".
Do not output source labels such as "Source 1:".
If the evidence does not contain the answer, return exactly:
{NOT_PRESENT_ANSWER}

Evidence:
{context}

Question: {question}

Direct factual answer:
""".strip()


def _tokenizer_max_length(tokenizer):
    model_max_length = getattr(
        tokenizer,
        "model_max_length",
        MAX_INPUT_TOKENS,
    )

    if not isinstance(model_max_length, int) or model_max_length > 100000:
        return MAX_INPUT_TOKENS

    return max(
        128,
        min(
            model_max_length,
            MAX_INPUT_TOKENS,
        ),
    )


def _is_citation_only(text):
    compact_text = re.sub(
        r"\s+",
        " ",
        text or "",
    ).strip()

    if not compact_text:
        return True

    return bool(
        re.fullmatch(
            r"(?:\[?Source\s+\d+\]?[.,;:\s]*)+",
            compact_text,
            flags=re.IGNORECASE,
        )
    )


def _strip_citations(text):
    return re.sub(
        r"\[\s*Source\s+\d+\s*\]",
        "",
        text or "",
        flags=re.IGNORECASE,
    ).strip()


def _clean_answer(text):
    answer = (
        text or ""
    ).strip()

    answer = re.sub(
        r"^(answer|final answer)\s*:\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    answer = re.sub(
        r"^direct factual answer\s*:\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    answer = re.sub(
        r"\bSource\s+(\d+)\s*:",
        r"[Source \1]",
        answer,
        flags=re.IGNORECASE,
    )

    answer = re.sub(
        r"\s+",
        " ",
        answer,
    ).strip()

    return answer


def _is_blocked_answer(text):
    answer_without_citations = _strip_citations(
        text
    )

    if not answer_without_citations:
        return True

    for pattern in BLOCKED_ANSWER_PATTERNS:
        if re.search(
            pattern,
            answer_without_citations,
            flags=re.IGNORECASE,
        ):
            return True

    return False


def _remove_generation_noise(text):
    """Remove benchmark/task annotations before extracting factual content."""

    cleaned_text = text or ""

    cleaned_text = re.sub(
        r"\b(?:easy\s+direct\s+table\s+lookup|benchmark|retrieval|metadata|hop\s+type)\b",
        " ",
        cleaned_text,
        flags=re.IGNORECASE,
    )
    cleaned_text = re.sub(
        r"\b(?:chunk|page|question\s*id)\s*[:#-]?\s*\w+\b",
        " ",
        cleaned_text,
        flags=re.IGNORECASE,
    )
    cleaned_text = re.sub(
        r"\b[EMH]\d+\b",
        " ",
        cleaned_text,
    )
    cleaned_text = re.sub(
        r"\s+",
        " ",
        cleaned_text,
    ).strip()

    return cleaned_text


def _extract_answer_field(text):
    """Prefer explicit answer fields from retrieved context over labels."""

    # Benchmark datasets often include the answer in a labeled field while
    # surrounding it with task IDs and metadata. Extract that field first so
    # generation does not copy the benchmark wrapper as the final answer.
    match = re.search(
        r"\b(?:Final\s+Answer|Answer|Result)\s*:\s*(.+?)(?=\b(?:Question|Context|Source|Chunk|Page|Easy\s+Direct|Benchmark|Hop\s+Type|Retrieval\s+Metadata|Final\s+Answer|Answer|Result)\b|$)",
        text or "",
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not match:
        return ""

    extracted_answer = _remove_generation_noise(
        match.group(1)
    )

    extracted_answer = re.split(
        r"(?<=[.!?])\s+",
        extracted_answer,
        maxsplit=1,
    )[0].strip(" -:;,.")

    return extracted_answer


def _company_from_question(question):
    match = re.search(
        r"\b(?:by|from|for|of)\s+([A-Z][A-Za-z0-9&._ -]*?)(?:\?|$)",
        question or "",
        flags=re.IGNORECASE,
    )

    if not match:
        return ""

    return match.group(1).strip(" ?.,")


def _naturalize_extracted_answer(answer_text, question):
    """Turn compact table answers into plain-English factual sentences."""

    compact_answer = _remove_generation_noise(
        answer_text
    ).strip(" -:;,.")

    if not compact_answer:
        return ""

    package_match = re.search(
        r"^(.+?)\s+(?:at|with|for)\s+(.+)$",
        compact_answer,
        flags=re.IGNORECASE,
    )

    if (
        package_match
        and re.search(
            r"\b(package|salary|lpa|ctc|offer)\b",
            question or "",
            flags=re.IGNORECASE,
        )
    ):
        company = _company_from_question(
            question
        ) or package_match.group(1).strip()
        package_value = package_match.group(2).strip(" .")

        return f"{company} offers a package of {package_value}."

    if not compact_answer.endswith((".", "?", "!")):
        compact_answer += "."

    return compact_answer


def _extracted_context_answer(question, retrieved_docs):
    """Extract direct factual answers from retrieved chunks before model fallback."""

    for source_index, doc in enumerate(retrieved_docs or [], start=1):
        content = getattr(
            doc,
            "page_content",
            "",
        )
        answer_text = _extract_answer_field(
            content
        )
        natural_answer = _naturalize_extracted_answer(
            answer_text,
            question,
        )

        if natural_answer:
            return f"{natural_answer} [Source {source_index}]"

    return ""


def _normal_text(text):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        text or "",
        flags=re.IGNORECASE,
    ).strip().lower()


def _repeats_question(answer, question):
    normalized_answer = _normal_text(
        _strip_citations(answer)
    )
    normalized_question = _normal_text(
        question
    )

    if not normalized_answer or not normalized_question:
        return False

    return (
        normalized_answer == normalized_question
        or normalized_answer.startswith(
            normalized_question
        )
    )


def _question_terms(question):
    terms = re.findall(
        r"[A-Za-z0-9]{4,}",
        question or "",
    )

    return {
        term.lower()
        for term in terms
    }


def _best_evidence_sentence(question, retrieved_docs):
    terms = _question_terms(
        question
    )
    best_sentence = ""
    best_source = 1
    best_score = -1

    for source_index, doc in enumerate(retrieved_docs or [], start=1):
        content = getattr(
            doc,
            "page_content",
            "",
        )
        content = _remove_generation_noise(
            content
        )
        sentences = re.split(
            r"(?<=[.!?])\s+",
            content,
        )

        for sentence in sentences:
            cleaned_sentence = re.sub(
                r"\s+",
                " ",
                sentence,
            ).strip()

            if len(cleaned_sentence) < 20:
                continue

            sentence_terms = set(
                re.findall(
                    r"[A-Za-z0-9]{4,}",
                    cleaned_sentence.lower(),
                )
            )
            score = len(
                terms & sentence_terms
            )

            if score > best_score:
                best_sentence = cleaned_sentence
                best_source = source_index
                best_score = score

    if not best_sentence:
        return NOT_PRESENT_ANSWER

    if len(best_sentence) > 240:
        best_sentence = best_sentence[:240].rsplit(
            " ",
            1,
        )[0].strip()

    if not best_sentence.endswith((".", "?", "!")):
        best_sentence += "."

    return f"{best_sentence} [Source {best_source}]"


def _stabilize_answer(answer, question, retrieved_docs):
    clean_answer = _clean_answer(
        answer
    )

    if (
        len(clean_answer) < MIN_ANSWER_CHARS
        or _is_citation_only(clean_answer)
        or _is_blocked_answer(clean_answer)
        or _repeats_question(
            clean_answer,
            question,
        )
    ):
        extracted_answer = _extracted_context_answer(
            question,
            retrieved_docs,
        )

        if extracted_answer:
            return extracted_answer

        return _best_evidence_sentence(
            question,
            retrieved_docs,
        )

    if "[Source" not in clean_answer:
        clean_answer = f"{clean_answer} [Source 1]"

    return clean_answer

# =========================
# Generate Answer
# =========================

def generate_answer(
    question,
    retrieved_docs,
):

    prompt = build_prompt(
        question,
        retrieved_docs,
    )

    tokenizer, model = (
        get_generator()
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=_tokenizer_max_length(
            tokenizer
        ),
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
        repetition_penalty=1.15,
    )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True,
    )

    return _stabilize_answer(
        generated_text,
        question,
        retrieved_docs,
    )
