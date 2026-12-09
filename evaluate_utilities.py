"""Build the JPS / OUR utilities vectorstore and score the RAG chain on a fixed question set.

Usage (PowerShell):
    $env:GOOGLE_API_KEY = "..."
    python evaluate_utilities.py

Writes evaluation/utilities_eval_results.json and evaluation/utilities_eval_results.md.
"""

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import app

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "data" / "docs" / "utilities"
STORE_NAME = "JPS and OUR Utilities"
OUT_DIR = ROOT / "evaluation"
MODEL = app.GOOGLE_MODELS[0]
TEMPERATURE = 0.5
TOP_P = 0.95

RATES = "JPS-Rate-Schedule-2023.pdf"
GS = "OUR-JPS-Guaranteed-Standards-2014-2019.pdf"
RELEASE = "OUR-Media-Release-GS-Amendments-2024-03-20.pdf"

REFUSAL = re.compile(
    r"(don't know|do not know|not (?:provided|mentioned|included|available|contain|specified|stated)"
    r"|no information|cannot (?:find|answer|determine)|isn't (?:in|provided|mentioned)|does not (?:contain|include|mention|provide|specify|state))",
    re.I,
)

# Each conversation is a list of turns. Turns after the first test the standalone-question step.
# "expect" holds regexes that must all match the answer; "evidence" must match a retrieved chunk.
QUESTIONS = [
    [{"id": "F1", "kind": "fact", "q": "What is the monthly customer charge for Rate 20 general service customers?",
      "expect": [r"1,?286\.87"], "evidence": r"1,?286\.87", "source": RATES}],
    [{"id": "F2", "kind": "fact", "q": "How much is the JPS reconnection fee?",
      "expect": [r"1,?650"], "evidence": r"1,?650", "source": RATES}],
    [{"id": "F3", "kind": "fact", "q": "What are the on-peak hours for the time-of-use option?",
      "expect": [r"6(:00)?\s*(p\.?m|PM)", r"10(:00)?\s*(p\.?m|PM)"], "evidence": r"On-peak hours", "source": RATES}],
    [{"id": "F4", "kind": "fact", "q": "What is the prepaid rate for residential customers for the first 117 kWh in a 30-day cycle?",
      "expect": [r"15\.72"], "evidence": r"15\.72", "source": RATES}],
    [{"id": "F5", "kind": "fact", "q": "What base exchange rate is used in the 2023 rate schedule?",
      "expect": [r"155"], "evidence": r"J\$155", "source": RATES}],
    [{"id": "F6", "kind": "fact", "q": "Within how many hours must JPS respond to emergency calls such as broken wires or fires?",
      "expect": [r"\b(5|five)\b"], "evidence": r"Response to Emergency calls", "source": GS}],
    [{"id": "F7", "kind": "fact", "q": "How quickly must JPS reconnect a customer after they pay the overdue amount and reconnection fee?",
      "expect": [r"(24|twenty-four)"], "evidence": r"twenty-four \(24\) hours", "source": GS}],
    [{"id": "F8", "kind": "fact", "q": "How are residential JPS customers compensated when a Guaranteed Standard is breached under the 2014-2019 scheme?",
      "expect": [r"reconnection fee"], "evidence": r"Equivalent to the reconnection fee", "source": GS}],
    [{"id": "F9", "kind": "fact", "q": "How long do customers have to submit a Guaranteed Standards claim to the utility?",
      "expect": [r"132"], "evidence": r"132 working days", "source": GS}],
    [{"id": "F10", "kind": "fact", "q": "Under the 2024 amendments, how soon must prepaid electricity be available after a successful top-up?",
      "expect": [r"(5|five) minutes"], "evidence": r"within five minutes", "source": RELEASE}],
    [{"id": "F11", "kind": "fact", "q": "How many Guaranteed Standards will JPS post-paid service have after the 2024 changes?",
      "expect": [r"\b(14|fourteen)\b"], "evidence": r"fourteen", "source": RELEASE}],
    [{"id": "C1", "kind": "fact", "q": "What does Guaranteed Standard EGS 9 require?",
      "expect": [r"(20|twenty)"], "evidence": r"EGS 9", "source": GS},
     {"id": "C2", "kind": "follow-up", "q": "Is the compensation for that standard automatic, or does the customer have to claim it?",
      "expect": [r"automatic"], "evidence": r"EGS 9", "source": GS}],
    [{"id": "R1", "kind": "refusal", "q": "What is the NWC water tariff per cubic metre?"}],
    [{"id": "R2", "kind": "refusal", "q": "When is the next scheduled power outage in Portmore?"}],
    [{"id": "R3", "kind": "refusal", "q": "What is the exact JPS fuel charge per kWh for November 2026?"}],
]


def build_store(api_key):
    persist_directory = app.LOCAL_VECTOR_STORE_DIR / STORE_NAME
    embeddings = GoogleGenerativeAIEmbeddings(model=app.EMBEDDING_MODEL, google_api_key=api_key)
    if (persist_directory / app.STORE_METADATA_FILE).exists():
        return Chroma(embedding_function=embeddings, persist_directory=persist_directory.as_posix())

    documents = []
    for pdf in sorted(CORPUS_DIR.glob("*.pdf")):
        documents.extend(PyPDFLoader(pdf.as_posix()).load())
    chunks = app.split_documents_to_chunks(documents)
    store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=persist_directory.as_posix()
    )
    (persist_directory / app.STORE_METADATA_FILE).write_text(
        json.dumps({"embedding_model": app.EMBEDDING_MODEL})
    )
    return store


def answer_text(answer):
    if isinstance(answer, list):
        return " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in answer)
    return str(answer)


def score_turn(turn, answer, sources):
    files = [os.path.basename(str(doc.metadata.get("source", ""))) for doc in sources]
    row = {
        "id": turn["id"],
        "kind": turn["kind"],
        "question": turn["q"],
        "answer": answer,
        "sources": [f"{name} p.{app._page_label(doc.metadata)}" for name, doc in zip(files, sources)],
    }
    if turn["kind"] == "refusal":
        row["refused"] = bool(REFUSAL.search(answer))
        return row
    row["retrieval_hit"] = any(
        name == turn["source"] and re.search(turn["evidence"], doc.page_content, re.I)
        for name, doc in zip(files, sources)
    )
    row["answer_correct"] = all(re.search(pattern, answer, re.I) for pattern in turn["expect"])
    return row


def write_report(rows, chunk_count):
    OUT_DIR.mkdir(exist_ok=True)
    answerable = [r for r in rows if r["kind"] != "refusal"]
    refusals = [r for r in rows if r["kind"] == "refusal"]
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "store": STORE_NAME,
        "chunks": chunk_count,
        "model": MODEL,
        "embedding_model": app.EMBEDDING_MODEL,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "k": app.RETRIEVER_K,
        "retrieval_hits": sum(r["retrieval_hit"] for r in answerable),
        "correct_answers": sum(r["answer_correct"] for r in answerable),
        "answerable": len(answerable),
        "refused": sum(r["refused"] for r in refusals),
        "refusal_questions": len(refusals),
    }
    (OUT_DIR / "utilities_eval_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Utilities evaluation run",
        "",
        f"Run at {summary['run_at']} on store **{STORE_NAME}** ({chunk_count} chunks). "
        f"Model `{MODEL}`, embeddings `{app.EMBEDDING_MODEL}`, temperature {TEMPERATURE}, top-p {TOP_P}, k = {app.RETRIEVER_K}.",
        "",
        f"- Retrieval hit: {summary['retrieval_hits']} / {summary['answerable']}",
        f"- Correct answer: {summary['correct_answers']} / {summary['answerable']}",
        f"- Refused out-of-corpus questions: {summary['refused']} / {summary['refusal_questions']}",
        "",
        "| ID | Type | Question | Retrieval hit | Correct / refused | Answer |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        hit = "n/a" if r["kind"] == "refusal" else ("yes" if r["retrieval_hit"] else "no")
        ok = r["refused"] if r["kind"] == "refusal" else r["answer_correct"]
        answer = " ".join(r["answer"].split()).replace("|", "\\|")
        lines.append(f"| {r['id']} | {r['kind']} | {r['question']} | {hit} | {'yes' if ok else 'no'} | {answer} |")
    (OUT_DIR / "utilities_eval_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        sys.exit("Set GOOGLE_API_KEY first.")

    st.session_state.google_api_key = api_key
    st.session_state.selected_model = MODEL
    st.session_state.temperature = TEMPERATURE
    st.session_state.top_p = TOP_P

    store = build_store(api_key)
    chunk_count = store._collection.count()
    retriever = app.create_retriever(store)

    rows = []
    for conversation in QUESTIONS:
        chain, _ = app.create_ConversationalRetrievalChain(retriever=retriever, language="english")
        for turn in conversation:
            response = chain.invoke({"question": turn["q"]})
            row = score_turn(turn, answer_text(response["answer"]), response["source_documents"])
            rows.append(row)
            print(f"{row['id']}: {row.get('answer_correct', row.get('refused'))}  {row['answer'][:90]!r}")
            time.sleep(1)

    summary = write_report(rows, chunk_count)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
