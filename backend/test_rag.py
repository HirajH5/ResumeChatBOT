import re
from pathlib import Path

if __package__:
    from .rag_engine import build_rag_chain
else:
    from rag_engine import build_rag_chain


def main() -> None:
    resume_path = Path(__file__).resolve().parent.parent / "sample_resume.pdf"
    if not resume_path.is_file():
        raise FileNotFoundError(f"Test resume not found: {resume_path}")

    print("Building RAG chain...", flush=True)
    chain = build_rag_chain(str(resume_path))
    print("RAG chain ready.", flush=True)
    cases = [
        (
            "Direct extraction",
            "Which programming languages are explicitly listed in the resume?",
            lambda answer: all(
                re.search(pattern, answer, re.IGNORECASE)
                for pattern in (
                    r"\bPython\b",
                    r"\bJava\b",
                    r"\bC\b",
                    r"\bC\+\+(?!\w)",
                    r"\bSQL\b",
                )
            ),
        ),
        (
            "Synthesis",
            "Summarize the candidate's Machine Learning internship in exactly 2 concise bullet points, covering responsibilities and evaluation methods. Use only details stated for that role; do not add an introduction.",
            lambda answer: (
                2
                <= len(re.findall(r"^\s*(?:[-*]|\d+[.)])\s+", answer, re.MULTILINE))
                <= 3
                and re.search(r"\b(?:data preprocessing|data cleaning|feature engineering)\b", answer, re.IGNORECASE)
                and re.search(r"\b(?:accuracy|precision|recall|F1-score)\b", answer, re.IGNORECASE)
                and not re.search(r"\b(?:stock|portfolio|certificate)\b", answer, re.IGNORECASE)
            ),
        ),
        (
            "Hallucination check",
            "Does the candidate have 5 years of Rust experience?",
            lambda answer: answer.strip().strip('"')
            == "Not mentioned in the resume.",
        ),
    ]

    failures = []
    for name, question, validate in cases:
        print(f"\nRunning {name}...", flush=True)
        answer = chain.invoke(question).strip()
        print(f"{name} response:\n{answer}", flush=True)
        if validate(answer):
            print(f"PASS: {name}", flush=True)
        else:
            print(f"FAIL: {name}", flush=True)
            failures.append(name)

    if failures:
        raise SystemExit(f"Mandatory test(s) failed: {', '.join(failures)}")

    print("\nAll mandatory tests passed. Ask questions about the resume; enter 'quit' to exit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        print(f"Assistant: {chain.invoke(question).strip()}")


if __name__ == "__main__":
    main()
