"""Optional differential test against a local checkout of the pinned nano-vLLM."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import random

from replay import Config, Request, Scheduler

FILES = {
    "engine/block_manager.py": "d0240374f589eaa85c4c7923b8970f2635ab7bc73adc5044fa2d273955b54242",
    "engine/scheduler.py": "e7302942c967d50bb525384fa4a6e0de988d199490479d4f5965d4211bcdbd08",
    "engine/sequence.py": "d5bb5c522d22554b5c36de745150ec8b601827ee0388058404dcceef1ae8290d",
    "sampling_params.py": "1e5146d1a06f5230ab049df1ea24814a1d73ba52c3ad22af04bd0f1c6293e0c0",
}


def load_reference(checkout):
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "nanovllm"
        (package / "engine").mkdir(parents=True)
        for path, digest in FILES.items():
            data = (checkout / "nanovllm" / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected upstream source: {path}")
            (package / path).write_bytes(data)
        # Skip GPU initialization. The scheduler only reads configuration fields.
        (package / "__init__.py").touch()
        (package / "engine/__init__.py").touch()
        (package / "config.py").write_text("from replay import Config\n")
        sys.path.insert(0, tmp)
        try:
            from nanovllm.engine.scheduler import Scheduler as Reference
            from nanovllm.engine.sequence import Sequence
            from nanovllm.sampling_params import SamplingParams
        finally:
            sys.path.pop(0)
    return Reference, Sequence, SamplingParams


def step(queue):
    batch, prefill = queue.schedule()
    decision = [(s.index, s.num_scheduled_tokens, s.num_cached_tokens) for s in batch]
    queue.postprocess(batch, [1000000 + s.index for s in batch], prefill)

    def state(seqs):
        return [
            (
                s.index,
                s.num_cached_tokens,
                s.num_completion_tokens,
                tuple(s.block_table),
            )
            for s in seqs
        ]

    manager = queue.block_manager
    return (
        prefill,
        decision,
        state(queue.running),
        state(queue.waiting),
        tuple(manager.free_block_ids),
        tuple(b.ref_count for b in manager.blocks),
    )


def compare(types, config, requests):
    Reference, Sequence, SamplingParams = types
    left, right = Reference(config), Scheduler(config)
    topics = {r.namespace: i for i, r in enumerate(requests)}
    for tick in range(10000):
        for i, r in enumerate(requests):
            if r.arrival != tick:
                continue
            local = r.build(i, config)
            # Upstream has no tenant key. Give each domain a distinct prefix
            # token on both sides so equivalence concerns the queue policy.
            local.token_ids[: r.shared_prefix] = [
                2000000 + topics[r.namespace]
            ] * r.shared_prefix
            local.last_token = local.token_ids[-1]
            original = Sequence(local.token_ids, SamplingParams(max_tokens=r.output))
            original.index = i
            original.block_size = config.kvcache_block_size
            left.add(original)
            right.add(local)
        if left.is_finished() != right.is_finished():
            raise AssertionError(f"different termination at {tick}")
        if left.is_finished():
            if all(r.arrival <= tick for r in requests):
                return tick
            continue
        if step(left) != step(right):
            raise AssertionError(f"scheduler state diverged at tick {tick}")
    raise RuntimeError("trace horizon exceeded")


def check(path):
    ref = load_reference(path)
    report = json.loads((Path(__file__).parent / "results/replay.json").read_text())
    ticks = {}
    for name, case in report.items():
        elapsed = compare(
            ref, Config(**case["config"]), [Request(**r) for r in case["requests"]]
        )
        if elapsed != case["metrics"]["upstream"]["ticks"]:
            raise AssertionError("published timeline differs")
        ticks[name] = elapsed
    rng = random.Random(1103)
    random_ticks = 0
    for _ in range(100):
        trace = [
            Request(
                rng.randrange(6),
                rng.randint(8, 72),
                rng.randint(1, 12),
                "test",
                rng.choice([0, 8]),
            )
            for _ in range(10)
        ]
        random_ticks += compare(
            ref,
            Config(
                max_num_seqs=rng.randint(1, 6),
                max_num_batched_tokens=rng.randint(8, 32),
            ),
            trace,
        )
    return dict(
        matched_ticks=ticks,
        random_cases=100,
        random_seed=1103,
        random_elapsed_ticks=random_ticks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    print(json.dumps(check(parser.parse_args().checkout), indent=2))
