import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel


load_dotenv()

MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ==========================================================
# ESEMPIO 1: soluzione matematica strutturata
# ==========================================================

class MathStep(BaseModel):
    explanation: str
    output: str


class MathReasoning(BaseModel):
    steps: list[MathStep]
    final_answer: str


def solve_math(question: str) -> MathReasoning:
    completion = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un insegnante di matematica. "
                    "Spiega la soluzione passo per passo."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        response_format=MathReasoning,
    )

    message = completion.choices[0].message

    if message.refusal:
        raise ValueError(f"Richiesta rifiutata: {message.refusal}")

    if message.parsed is None:
        raise ValueError("Non è stato restituito un risultato strutturato.")

    return message.parsed


# ==========================================================
# ESEMPIO 2: analisi strutturata di un candidato
# ==========================================================

class CandidateProfile(BaseModel):
    full_name: str
    desired_role: str
    years_experience: int
    skills: list[str]
    education: str
    suitability: Literal["bassa", "media", "alta"]
    summary: str


def analyze_candidate(candidate_text: str) -> CandidateProfile:
    completion = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un assistente HR. Estrai dal testo le informazioni "
                    "del candidato e restituiscile nella struttura richiesta."
                ),
            },
            {
                "role": "user",
                "content": candidate_text,
            },
        ],
        response_format=CandidateProfile,
    )

    message = completion.choices[0].message

    if message.refusal:
        raise ValueError(f"Richiesta rifiutata: {message.refusal}")

    if message.parsed is None:
        raise ValueError("Non è stato restituito un risultato strutturato.")

    return message.parsed


def main() -> None:
    print("=== ESEMPIO 1: RAGIONAMENTO MATEMATICO ===")

    math_result = solve_math("Risolvi l'equazione 8x - 12 = 28")

    print(math_result.model_dump_json(indent=2))


    print("\n=== ESEMPIO 2: PROFILO DEL CANDIDATO ===")

    candidate = """
    Giulia Bianchi desidera lavorare come Digital Marketing Specialist.
    Possiede cinque anni di esperienza nel marketing digitale.
    Conosce SEO, Google Ads, social media marketing e Google Analytics.
    Ha una laurea in Economia e Marketing.
    """

    candidate_result = analyze_candidate(candidate)

    print(candidate_result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()