"""CLI."""
from __future__ import annotations
import argparse
from .core import Benchmark


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medqa-bench")
    ap.add_argument("--datasets", default="medqa_usmle,med_halt", help="comma list")
    ap.add_argument("--n", type=int, default=None, help="rows per dataset")
    ap.add_argument("--output", default="medqa_report.html")
    args = ap.parse_args(argv)

    def stub(q, options):
        return "A"

    ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
    result = Benchmark(ds).run(stub, n_per_dataset=args.n)
    print(result.summary())
    result.to_html(args.output)
    print(f"\nHTML report -> {args.output}")


if __name__ == "__main__":
    main()
