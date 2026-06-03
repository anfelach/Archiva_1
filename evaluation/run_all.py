"""
Main entry point for the evaluation suite.

Usage:
    python -m evaluation.run_all --stage all --strategy baseline
    python -m evaluation.run_all --stage retrieval --strategy baseline --k 6
    python -m evaluation.run_all --stage component
    python -m evaluation.run_all --stage pipeline
    python -m evaluation.run_all --report-only
    python -m evaluation.run_all --stage pipeline --category edge_case
    python -m evaluation.run_all --stage pipeline --framework deepeval
    python -m evaluation.run_all --stage pipeline --framework both --category edge_case
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.config import K_DEFAULT, STRATEGIES, FRAMEWORKS
from evaluation.dataset import (
    ALL_QUESTIONS, RETRIEVAL_QUESTIONS, RESPONSE_QUESTIONS, PIPELINE_QUESTIONS,
    get_questions_by_category,
)
from evaluation.report import write_report


def main():
    parser = argparse.ArgumentParser(description="RAGBASE Evaluation Suite")
    parser.add_argument(
        "--stage",
        choices=["retrieval", "component", "pipeline", "all"],
        default="all",
        help="Which evaluation stage to run",
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="baseline",
        help="Retrieval strategy to use",
    )
    parser.add_argument("--k", type=int, default=K_DEFAULT, help="Top-k for retrieval")
    parser.add_argument("--report-only", action="store_true", help="Generate report from existing CSVs only")
    parser.add_argument("--category", type=str, default=None, help="Filter questions by category")
    parser.add_argument(
        "--framework",
        choices=FRAMEWORKS,
        default="ragas",
        help="Evaluation framework: ragas, deepeval, or both for side-by-side comparison",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  RAGBASE EVALUATION SUITE")
    print(f"  Total questions: {len(ALL_QUESTIONS)}")
    print(f"  Retrieval: {len(RETRIEVAL_QUESTIONS)}  |  "
          f"Response: {len(RESPONSE_QUESTIONS)}  |  "
          f"Pipeline: {len(PIPELINE_QUESTIONS)}")
    print(f"  Framework: {args.framework}")
    print("=" * 60)

    if args.report_only:
        write_report()
        return

    category_filter = None
    if args.category:
        category_filter = get_questions_by_category(args.category)
        if not category_filter:
            print(f"No questions found for category '{args.category}'")
            return
        print(f"  Filtered to category '{args.category}': {len(category_filter)} questions")

    if args.stage in ("retrieval", "all"):
        from evaluation.run_retrieval_eval import run_stage1
        questions = category_filter if category_filter else None
        run_stage1(strategy=args.strategy, k=args.k, questions=questions, framework=args.framework)

    if args.stage in ("component", "all"):
        from evaluation.run_component_eval import run_stage2
        questions = category_filter if category_filter else None
        run_stage2(strategy=args.strategy, k=args.k, questions=questions, framework=args.framework)

    if args.stage in ("pipeline", "all"):
        from evaluation.run_pipeline_eval import run_stage3
        questions = category_filter if category_filter else None
        run_stage3(strategy=args.strategy, k=args.k, questions=questions, framework=args.framework)

    write_report()


if __name__ == "__main__":
    main()
