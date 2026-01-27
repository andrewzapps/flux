#!/usr/bin/env python3
import os
import sys
import time
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
os.chdir(_project_root)

from core.orchestration import answer_question


def main():
    print("RAG Agent - Type 'quit' to exit\n")
    
    while True:
        question = input("Q: ").strip()
        
        if not question:
            continue
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        print()
        start = time.time()
        answer = answer_question(question)
        elapsed = time.time() - start
        
        print(f"\n{'=' * 60}\nANSWER\n{'=' * 60}\n")
        print(answer.answer.replace("**", "").replace("__", ""))
        
        if answer.citations:
            print(f"\n{'-' * 40}\nCitations:")
            for c in answer.citations:
                print(f"  [{c.chunk_id}] {c.source or 'unknown'}")
        
        print(f"\n[{answer.confidence:.0%} confidence | {answer.retrieval_quality} | {elapsed:.1f}s]\n")


if __name__ == "__main__":
    main()
