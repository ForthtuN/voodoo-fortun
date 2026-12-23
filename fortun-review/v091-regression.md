# FortuN 0.9.1: regression-review packet

This is an independently authored review plan and test oracle, not the upstream source or a runnable release. It adds no workflow, vendored code, shader, game file, saved setting or profiling data.

## Decisions to review

- Heap uses the upstream deferred-release budget for native and tuned allocations. One driver-owned release and queued releases must count against the same finite budget.
- A rejected texture-arena allocation permits one reuse-only recheck. It must not immediately allocate again, wait for a worker or discard newly published space.
- Distinguish placed render targets from committed resources. Only the latter should enter committed-target residency tracking; account for the placed heap once.
- Keep the stock 0.9.1 launcher and shader sources. Recording priority is opt-in and must not also elevate translator workers or combine with the alternative title-recording boost.

## Synthetic cases before a lawful build

| Scenario | Expected invariant |
| --- | --- |
| Two producers would each fit in the remaining budget, but both together would exceed it | At most one reservation succeeds; a refusal leaves the ledger unchanged. |
| The queue is closed or full after a reservation | The unqueued work and the reservation are both reconciled once. |
| Allocation fails while another producer supplies usable space | Consume that space once without allocating again. |
| Allocation fails, a producer supplies space, and the request has since become invalid | Return no cut and do not consume the newly published space. |
| No producer publishes space after a failed allocation | Return promptly; no retry loop, blocking wait, or extra refill. |
| A placed render target falls back to committed | The successful committed fallback is tracked once; the failed attempt does not linger. |

## Original oracle for future CI reports

Use one clean upstream result and both custom modes from the same Windows runner class, toolchain and test suite. Each report must provide a stable suite ID and full failed-case names, not merely a count. Run this reference logic only in an authorized validation job, not on the project PC.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    suite_key: str  # version + toolchain + runner image + test entry point
    passed: int
    failed_count: int
    failed_names: tuple[str, ...]


def new_failures(stock: Result, heap_off: Result, heap_on: Result):
    reports = (stock, heap_off, heap_on)
    if not stock.suite_key or any(r.suite_key != stock.suite_key for r in reports):
        raise ValueError('incompatible test reference')
    for report in reports:
        names = report.failed_names
        if (report.passed < 1 or report.failed_count != len(names)
                or len(set(names)) != len(names)
                or any(not name or name.strip() != name for name in names)):
            raise ValueError('incomplete or inconsistent test results')
    reference = set(stock.failed_names)
    return {
        'heap_off': sorted(set(heap_off.failed_names) - reference),
        'heap_on': sorted(set(heap_on.failed_names) - reference),
    }


# Equal counts are not enough: a different failing test must be surfaced.
stock = Result('windows-v091-suite', 20, 1, ('inherited',))
off = Result('windows-v091-suite', 20, 1, ('inherited',))
on = Result('windows-v091-suite', 20, 1, ('new_in_heap',))
assert new_failures(stock, off, on) == {
    'heap_off': [], 'heap_on': ['new_in_heap'],
}
```

A report with no new failures is not necessarily green and says nothing about FPS or runtime correctness. Keep inherited failures visible, keep the same gates, verify the existing profiling input and package identity independently, and compare performance only on matching hardware and workloads.
