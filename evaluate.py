"""Local Hybrid RAG evaluation commands. Run --help for the reproducible workflow."""
import argparse
import asyncio
from pathlib import Path
from uuid import UUID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["baseline","tune","test","answers","ragas","promote","reindex","performance"])
    parser.add_argument("document_id",type=UUID)
    parser.add_argument("--variant",choices=["baseline","optimized"],default="optimized")
    parser.add_argument("--cases",default="q02,q12,q24,q40")
    args = parser.parse_args()
    document = Path("data") / str(args.document_id)
    if not (document/"source.pdf").exists():
        parser.error("Unknown document ID.")
    if args.stage=="performance":
        from evaluation.performance import run_performance
        print(run_performance(document))
    elif args.stage=="ragas":
        from evaluation.ragas_local import score
        asyncio.run(score(document,args.variant,args.cases.split(",")))
    elif args.stage=="answers":
        from evaluation.answers import run_answers
        run_answers(document,args.variant,args.cases.split(","))
    elif args.stage=="reindex":
        import main as app
        print(app.reindex_document(args.document_id))
    else:
        from evaluation.harness import run_baseline,run_tuning,run_test,promote
        {"baseline":run_baseline,"tune":run_tuning,"test":run_test,"promote":promote}[args.stage](document)


if __name__=="__main__":
    main()
