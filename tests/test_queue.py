import random
import unittest
import json
from pathlib import Path
from replay import Config, FairQueue, Request, replay, experiment, summarize


class Tests(unittest.TestCase):
    def test_chunked_prefill_and_idle_clock(self):
        r = [Request(6, 65, 3)]
        data = replay(r, policy=FairQueue)
        self.assertEqual(data["times"], [[9, 10, 11]])
        self.assertEqual(summarize(r, data)["p95_ttft"], 3)
        self.assertEqual(data["processed_tokens"], 67)

    def test_decode_gets_turn(self):
        stream = [Request(0, 8, 10)] + [Request(i, 64, 1) for i in range(1, 10)]
        self.assertEqual(replay(stream)["times"][0][:2], [1, 20])
        steps = replay(stream, policy=FairQueue)["times"][0]
        self.assertTrue(all(b - a <= 3 for a, b in zip(steps, steps[1:])))

    def test_round_robin(self):
        reqs = [Request(0, 8, 6) for _ in range(3)]
        data = replay(reqs, Config(max_num_seqs=1), lambda c: FairQueue(c, burst=None))
        self.assertEqual([ts[1] for ts in data["times"]], [4, 5, 6])

    def test_tenant_boundary(self):
        first = Request(0, 24, 1, "A", 16)
        for scope, work in [("A", 32), ("B", 48)]:
            r = replay([first, Request(1, 24, 1, scope, 16)], policy=FairQueue)
            self.assertEqual(r["processed_tokens"], work)

    def test_credit_live_prefix(self):
        cfg = Config(num_kvcache_blocks=5)
        reqs = [Request(i, 24, 2, "A", 16) for i in range(2)]
        # Each needs 4 blocks, a shared pair still needs 6. No overbooking.
        self.assertEqual(replay(reqs, cfg, FairQueue)["times"][1][0], 3)
        cfg = Config(num_kvcache_blocks=6)
        self.assertEqual(replay(reqs, cfg, FairQueue)["times"][1][0], 2)
        self.assertEqual(
            replay(reqs, cfg, lambda c: FairQueue(c, credit_shared=False))["times"][1][
                0
            ],
            3,
        )

    def test_last_generated_token_does_not_need_a_block(self):
        cfg = Config(num_kvcache_blocks=1)
        self.assertEqual(replay([Request(0, 8, 1)], cfg, FairQueue)["peak_blocks"], 1)
        with self.assertRaises(ValueError):
            replay([Request(0, 8, 2)], cfg, FairQueue)

    def test_randomized_conservation(self):
        rng = random.Random(101)
        for _ in range(100):
            cfg = Config(
                max_num_seqs=rng.randint(1, 4),
                max_num_batched_tokens=rng.randint(4, 19),
                num_kvcache_blocks=rng.randint(6, 24),
            )
            reqs = [
                Request(
                    rng.randrange(15),
                    rng.randint(16, 32),
                    rng.randint(1, 17),
                    rng.choice("AB"),
                    16,
                )
                for _ in range(15)
            ]
            result = replay(reqs, cfg, FairQueue)
            self.assertEqual(result["preemptions"], 0)
            self.assertLessEqual(result["peak_blocks"], cfg.num_kvcache_blocks)

    def test_reproducible_report(self):
        self.assertEqual(
            experiment(),
            json.loads(
                (
                    Path(__file__).resolve().parents[1] / "results/replay.json"
                ).read_text()
            ),
        )
