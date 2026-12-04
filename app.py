
# ==========================================
# CONSTRAINED RAG ANSWER GENERATOR
# ==========================================

import os
from dotenv import load_dotenv
from openai import OpenAI

from prompt_template import build_prompt

load_dotenv()

ABSTAIN_RESPONSE = (
    "I don't know based on the provided passages."
)


def generate_answer(query, passages, client=None, model=None):
    """
    Generate an evidence-based answer using retrieved passages.

    Args:
        query (str): User's question.
        passages (list): Retrieved text passages.
        client: Optional OpenAI client (useful for testing).
        model (str): Optional model name.

    Returns:
        str: Grounded answer or an abstention response.
    """

    # Validate query
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    # Validate passages
    if not isinstance(passages, list):
        raise TypeError("Passages must be a list.")

    # Remove empty passages
    valid_passages = [
        passage.strip()
        for passage in passages
        if isinstance(passage, str) and passage.strip()
    ]

    # Handle empty evidence
    if not valid_passages:
        return ABSTAIN_RESPONSE

    # Build constrained prompt
    prompt = build_prompt(query, valid_passages)

    # Create API client if not provided
    if client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is missing. "
                "Configure your API key or provide a test client."
            )

        client = OpenAI()

    selected_model = (
        model or os.getenv("OPENAI_MODEL", "gpt-5.5")
    )

    try:
        # Generate response using OpenAI Responses API
        response = client.responses.create(
            model=selected_model,
            input=prompt,
            store=False
        )

        answer = response.output_text.strip()

        # Handle empty model output
        if not answer:
            return ABSTAIN_RESPONSE

        return answer

    except Exception as error:
        raise RuntimeError(
            f"Answer generation failed: {error}"
        ) from error


# ==========================================
# SIMPLE MANUAL TEST
# ==========================================

if __name__ == "__main__":

    sample_query = "What is the company's refund period?"

    sample_passages = [
        "Customers can request a refund within 30 days "
        "of purchasing a product."
    ]

    try:
        result = generate_answer(
            sample_query,
            sample_passages
        )

        print("\nUSER QUESTION:")
        print(sample_query)

        print("\nGENERATED ANSWER:")
        print(result)

    except RuntimeError as error:
        print("\nERROR:", error)
