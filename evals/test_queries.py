"""
Run this to evaluate your agent across multiple queries.
Usage: python -m evals.test_queries
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph.graph import graph
from graph.state import ResearchState

TEST_CASES = [
    {
        "query": "What are the latest advances in quantum computing in 2024?",
        "expected_keywords": ["qubit", "error", "IBM", "Google", "quantum"],
        "min_score": 6,
    },
    {
        "query": "How does CRISPR gene editing work and what are its applications?",
        "expected_keywords": ["CRISPR", "DNA", "Cas9", "genome", "protein"],
        "min_score": 6,
    },
    {
        "query": "What is the current state of large language models?",
        "expected_keywords": ["GPT", "Claude", "transformer", "training", "benchmark"],
        "min_score": 6,
    },
]


def run_single_eval(test_case: dict, idx: int) -> dict:
    thread_id = f"eval-{idx}-{test_case['query'][:20].replace(' ', '-')}"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[{idx+1}/{len(TEST_CASES)}] Query: {test_case['query'][:60]}...")

    initial_state: ResearchState = {
        "query": test_case["query"],
        "search_results": [],
        "summaries": [],
        "critique": None,
        "quality_score": None,
        "approval_status": "pending",
        "human_feedback": None,
        "final_report": None,
        "error": None,
    }

    try:
        # Run until paused
        graph.invoke(initial_state, config)

        # Auto-approve for eval
        graph.update_state(config, {
            "approval_status": "approved",
            "human_feedback": "Auto-approved for evaluation.",
        })

        # Run to completion
        result = graph.invoke(None, config)

        # Score it
        report = (result.get("final_report") or "").lower()
        keywords_found = [k for k in test_case["expected_keywords"] if k.lower() in report]
        keyword_coverage = len(keywords_found) / len(test_case["expected_keywords"])
        quality_score = result.get("quality_score", 0) or 0

        passed = (
            keyword_coverage >= 0.5
            and quality_score >= test_case["min_score"]
            and not result.get("error")
        )

        print(f"   Quality score: {quality_score}/10")
        print(f"   Keyword coverage: {keyword_coverage:.0%} ({keywords_found})")
        print(f"   Result: {'✅ PASS' if passed else '❌ FAIL'}")

        return {
            "query": test_case["query"],
            "passed": passed,
            "quality_score": quality_score,
            "keyword_coverage": keyword_coverage,
            "error": result.get("error"),
        }

    except Exception as e:
        print(f"   ❌ EXCEPTION: {e}")
        return {
            "query": test_case["query"],
            "passed": False,
            "quality_score": 0,
            "keyword_coverage": 0,
            "error": str(e),
        }


def run_all_evals():
    print("\n" + "="*60)
    print("RUNNING EVALUATION SUITE")
    print("="*60)

    results = [run_single_eval(tc, i) for i, tc in enumerate(TEST_CASES)]

    passed = sum(r["passed"] for r in results)
    total = len(results)
    avg_score = sum(r["quality_score"] for r in results) / total
    avg_coverage = sum(r["keyword_coverage"] for r in results) / total

    print("\n" + "="*60)
    print("EVAL RESULTS SUMMARY")
    print("="*60)
    print(f"Pass rate:        {passed}/{total} ({passed/total:.0%})")
    print(f"Avg quality:      {avg_score:.1f}/10")
    print(f"Avg kw coverage:  {avg_coverage:.0%}")
    print("="*60)

    # These numbers go in your README
    return {"pass_rate": passed/total, "avg_quality": avg_score}


if __name__ == "__main__":
    run_all_evals()