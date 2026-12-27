# Adapted from nano-vllm, see UPSTREAM.md and LICENSE.
from collections import deque

from dataclasses import dataclass
from sequence import Sequence, SequenceStatus
from block_manager import BlockManager


@dataclass(frozen=True)
class Config:
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 32
    kvcache_block_size: int = 8
    num_kvcache_blocks: int = 512
    eos: int = -1

    def __post_init__(self):
        if not (
            1 <= self.max_num_seqs <= self.max_num_batched_tokens
            and self.kvcache_block_size >= 2
            and self.num_kvcache_blocks >= 1
        ):
            raise ValueError("Invalid batch or cache limits")


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        self.preemptions = 0
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        if (
            seq.block_size != self.block_size
            or seq.max_tokens < 1
            or self.demand(seq) > len(self.block_manager.blocks)
        ):
            raise ValueError("Request cannot finish within the cache")
        self.waiting.append(seq)

    def demand(self, seq):
        # The last sampled token will never be fed back into the model.
        return (
            seq.num_prompt_tokens + seq.max_tokens - 1 + self.block_size - 1
        ) // self.block_size

    def admit(self, seq):
        return True

    def prefer_decode(self):
        return False

    def requeue(self, scheduled):
        self.running.extendleft(reversed(scheduled))

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while (
            self.waiting
            and not self.prefer_decode()
            and len(scheduled_seqs) < self.max_num_seqs
        ):
            seq = self.waiting[0]
            if not seq.block_table and not self.admit(seq):
                break
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if (
                remaining < num_tokens and scheduled_seqs
            ):  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.requeue(scheduled_seqs)
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        self.preemptions += 1
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (
                not seq.ignore_eos and token_id == self.eos
            ) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)


class FairQueue(Scheduler):
    """Independently switchable policies for controlled ablations."""

    def __init__(
        self, config, *, burst=2, rotate=True, reserve=True, credit_shared=True
    ):
        super().__init__(config)
        if burst is not None and burst < 1:
            raise ValueError("burst must be positive")
        self.burst = burst
        self.streak = 0
        self.rotate = rotate
        self.reserve = reserve
        self.credit_shared = credit_shared

    def admit(self, seq):
        if not self.reserve:
            return True
        # Completed prefills from this batch already appear in running.
        # A partially prefilled sequence exhausts the batch token budget.
        committed = sum(self.demand(s) for s in self.running)
        if self.credit_shared:
            # Count physical blocks once. An evicted/free prefix still needs a
            # physical slot when brought back, so only live matches earn credit.
            table_entries = sum(len(s.block_table) for s in self.running)
            committed -= table_entries - len(self.block_manager.used_block_ids)
            _, live_matches = self.block_manager.prefix_usage(seq)
            committed -= live_matches
        return committed + self.demand(seq) <= len(self.block_manager.blocks)

    def prefer_decode(self):
        return bool(
            self.running and self.burst is not None and self.streak >= self.burst
        )

    def requeue(self, scheduled):
        if self.rotate:
            self.running.extend(scheduled)
        else:
            super().requeue(scheduled)

    def schedule(self):
        batch, prefill = super().schedule()
        self.streak = self.streak + 1 if prefill else 0
        return batch, prefill
