import math
import random
from typing import Iterator, List


class BalancedBatchSampler:
    """
    Ensures each batch has at least one positive sample (segment with annotations).

    Works with DJHighlightDataset which exposes `segments`, where each segment
    has key 'annotations' as a list.
    """

    def __init__(self, dataset, batch_size: int, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last

        self.pos_indices: List[int] = [i for i, seg in enumerate(dataset.segments) if len(seg['annotations']) > 0]
        self.all_indices: List[int] = list(range(len(dataset)))

        if len(self.pos_indices) == 0:
            # Fallback to regular batching if no positives
            self.pos_indices = self.all_indices

        self.num_batches = math.floor(len(self.dataset) / self.batch_size) if drop_last else math.ceil(len(self.dataset) / self.batch_size)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_batches):
            batch = []
            # Ensure at least one positive
            pidx = random.choice(self.pos_indices)
            batch.append(pidx)

            # Fill the rest
            while len(batch) < self.batch_size:
                ridx = random.choice(self.all_indices)
                if ridx not in batch:
                    batch.append(ridx)

            random.shuffle(batch)
            yield batch

