"""Run every experiment and regenerate results/ and the generated docs. `make reproduce`."""
from __future__ import annotations

import time


def main() -> None:
    t0 = time.time()
    from experiments import budget, predictions, render_docs, weights, workload
    steps = [("workload from the file headers", workload.main),
             ("what the weights look like", weights.main),
             ("the budget table from the measured blocks", budget.main),
             ("score the pre-registered predictions (after the budget, which scores 12 of them)", predictions.main),
             ("render docs from results", render_docs.main)]
    for name, fn in steps:
        t = time.time()
        fn()
        print(f"[{time.time() - t:6.1f}s] {name}")
    print(f"done in {time.time() - t0:.1f}s; see results/ and docs/")


if __name__ == "__main__":
    main()
