"""Run deterministic token-length traces against the real queue and block state."""

import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from math import ceil

from scheduler import Config, FairQueue, Scheduler
from sequence import Sequence, SequenceStatus
from sampling_params import SamplingParams


@dataclass(frozen=True)
class Request:
    arrival: int
    prompt: int
    output: int
    namespace: str = "demo"
    shared_prefix: int = 0

    def build(self, index, config):
        if (
            self.arrival < 0
            or self.prompt < 1
            or not 0 <= self.shared_prefix <= self.prompt
        ):
            raise ValueError("Invalid trace")
        ids = [0] * self.shared_prefix + [index + 1] * (
            self.prompt - self.shared_prefix
        )
        seq = Sequence(
            ids,
            SamplingParams(max_tokens=self.output),
            namespace=self.namespace,
            block_size=config.kvcache_block_size,
        )
        seq.index = index
        return seq


def audit(queue, active):
    """Check queue membership, conservation of blocks and every reference count."""
    states = list(queue.waiting) + list(queue.running)
    assert len(states) == len(active) and set(states) == active
    assert all(s.status == SequenceStatus.RUNNING for s in queue.running)
    assert all(s.status == SequenceStatus.WAITING for s in queue.waiting)
    manager = queue.block_manager
    refs = Counter(b for seq in states for b in seq.block_table)
    free = set(manager.free_block_ids)
    assert len(free) == len(manager.free_block_ids)
    assert set(refs) == manager.used_block_ids
    assert not free.intersection(refs)
    assert free.union(refs) == set(range(len(manager.blocks)))
    assert all(block.ref_count == refs[block.block_id] for block in manager.blocks)
    assert all(
        s.num_cached_tokens <= len(s.block_table) * queue.block_size for s in states
    )


def replay(requests, config=Config(), policy=Scheduler, *, limit=10000):
    queue = policy(config)
    pending = deque(sorted(enumerate(requests), key=lambda x: x[1].arrival))
    times = [[] for _ in requests]
    active = set()
    tick = peak = work = 0
    while pending or active:
        if not active:
            tick = pending[0][1].arrival
        if tick >= limit:
            raise RuntimeError(
                "Trace horizon exceeded. Check preemption churn or arrival time."
            )
        while pending and pending[0][1].arrival <= tick:
            i, req = pending.popleft()
            seq = req.build(i, config)
            queue.add(seq)
            active.add(seq)
        batch, prefill = queue.schedule()
        cost = sum(seq.num_scheduled_tokens for seq in batch)
        assert 0 < cost <= config.max_num_batched_tokens
        assert len(batch) == len(set(batch)) <= config.max_num_seqs
        peak = max(peak, len(queue.block_manager.used_block_ids))
        work += cost
        before = [s.num_completion_tokens for s in batch]
        # Ignore logits: one deterministic synthetic token per completed step.
        queue.postprocess(batch, [1000000 + s.index for s in batch], prefill)
        tick += 1
        for seq, n in zip(batch, before):
            if seq.num_completion_tokens > n:
                times[seq.index].append(tick)
            if seq.is_finished:
                active.remove(seq)
        audit(queue, active)
    assert all(len(ts) == r.output for r, ts in zip(requests, times))
    return dict(
        times=times,
        ticks=tick,
        peak_blocks=peak,
        processed_tokens=work,
        preemptions=queue.preemptions,
    )


def summarize(requests, result):
    timestamps = result["times"]
    ttft = sorted(ts[0] - r.arrival for r, ts in zip(requests, timestamps))
    gaps = sorted(b - a for ts in timestamps for a, b in zip(ts, ts[1:]))

    def p95(data):
        return data[ceil(0.95 * len(data)) - 1] if data else None

    return {
        **{k: v for k, v in result.items() if k != "times"},
        "p95_ttft": p95(ttft),
        "p95_gap": p95(gaps),
        "max_gap": max(gaps, default=None),
        "output_tokens": sum(map(len, timestamps)),
    }


def experiment():
    policies = {
        "upstream": Scheduler,
        "rotate": lambda c: FairQueue(c, burst=None, reserve=False),
        "rotate+burst": lambda c: FairQueue(c, reserve=False),
        "reserve": lambda c: FairQueue(c, credit_shared=False),
        "fairqueue": FairQueue,
    }
    scenarios = {
        "stream": (
            Config(),
            [Request(0, 8, 20)] + [Request(i, 64, 8) for i in range(1, 25)],
        ),
        "pressure": (
            Config(num_kvcache_blocks=12),
            [Request(0, 16, 12) for _ in range(8)],
        ),
        "prefix": (
            Config(num_kvcache_blocks=20),
            [Request(i // 2, 32, 12, "team-" + str(i % 2), 24) for i in range(12)],
        ),
    }
    return {
        case: dict(
            config=asdict(cfg),
            requests=[asdict(r) for r in reqs],
            metrics={
                name: summarize(reqs, replay(reqs, cfg, p))
                for name, p in policies.items()
            },
        )
        for case, (cfg, reqs) in scenarios.items()
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
