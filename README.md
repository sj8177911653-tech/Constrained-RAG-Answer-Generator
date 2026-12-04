# Constrained Answer Generator for a RAG Pipeline

## 1. Project Overview

The Constrained Answer Generator is a component of a Retrieval-Augmented Generation (RAG) pipeline that generates answers strictly from retrieved passages.

It ensures that responses are grounded in the provided source material and prevents unsupported information or hallucinations. When sufficient evidence is unavailable, the system explicitly responds with "I don't know."

## 2. Problem Statement

Large Language Models can sometimes generate incorrect or fabricated information. This creates serious risks in applications such as customer support, legal research, and information retrieval.

This project addresses the problem by restricting answer generation to retrieved documents and introducing an evidence-based refusal mechanism.

## 3. Objectives

- Design a prompt template for grounded answer generation.
- Generate responses using retrieved passages only.
- Refuse to answer when evidence is insufficient.
- Handle empty and irrelevant passages.
- Identify partially supported information.
- Protect against prompt injection attempts.
- Evaluate the system using automated test cases.

## 4. System Architecture

The system follows this workflow:

1. Receive a user query.
2. Collect retrieved passages.
3. Validate the query and passage inputs.
4. Construct a constrained prompt.
5. Send the prompt to the language model or test client.
6. Evaluate available evidence.
7. Generate a grounded answer or return "I don't know."

## 5. Technologies Used

- Python
- OpenAI API
- Prompt Engineering
- Retrieval-Augmented Generation (RAG)
- Python Unittest
- Python-dotenv

## 6. Implementation

The system consists of the following major components:

### Prompt Template
Instructs the language model to use only the supplied passages and avoid unsupported claims.

### Answer Generation Function
Accepts a query and retrieved passages and returns a constrained response.

### Evidence Handling
Handles empty, irrelevant, partially relevant, and fully relevant passages.

### Mock Client
Allows testing without consuming API credits.

## 7. Testing and Evaluation

The project includes seven automated test cases.

| Test Case | Result |
|---|---|
| Empty Passages | PASS |
| Fully Supported Answer | PASS |
| Invalid Query | PASS |
| Irrelevant Passages | PASS |
| Partially Supported Answer | PASS |
| Prompt Injection Handling | PASS |
| Unsupported Information | PASS |

**Overall Result: 7/7 Tests Passed**

## 8. Real-World Applications

- Customer Support Systems
- Legal Document Research
- Enterprise Knowledge Management
- Medical Information Retrieval
- Document Question Answering

## 9. Installation and Execution

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Constrained_RAG_Answer_Generator
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run automated tests:

```bash
python -m unittest test_generator.py -v
```

Run the application:

```bash
python app.py
```

Note: Live OpenAI API execution requires a valid API key and available API credits. Mock-client testing does not require API credits.

## 10. Conclusion

The Constrained Answer Generator demonstrates how prompt engineering and evidence-based answer generation can reduce hallucinations in RAG systems.

By using retrieved passages as the only permitted source of information and refusing unsupported queries, the system improves answer reliability, transparency, and trustworthiness.

**Project Status: Successfully Implemented and Tested.**