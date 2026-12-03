"""Mix complete-task coverage with targeted right-hand examples from the train split."""
from collections import defaultdict

import numpy as np

from grasp_sampling import GraspSampler


class RightPlacementSampler(GraspSampler):
    names = ("other", "right_lift", "right_placement")
    counts = (7, 3, 4)

    def __init__(self, manifest, rows):
        events = defaultdict(dict)
        for event in manifest["events"]:
            events[event["path"]][event["object"]] = event
        self.labels = np.zeros(manifest["total_windows"], dtype=np.uint8)
        offset = 0
        for row in rows:
            count = row["windows"]
            starts = np.concatenate([np.arange(a, b) for a, b in row["valid_ranges"]])[:count]
            labels = self.labels[offset:offset + count]
            for obj in ("milk", "meat"):
                event = events[row["path"]][obj]
                lift, placed = event["lift"], event["placed"]
                labels[(starts >= lift - 20) & (starts <= lift + 10)] = 1
                labels[(starts >= placed - 16) & (starts <= placed + 40)] = 2
            offset += count
        if offset != len(self.labels):
            raise ValueError("Phase and training manifests have different window counts")
        self.pools = [np.flatnonzero(self.labels == label) for label in range(len(self.names))]

    def schedule(self, steps, seed, batch_size, step_offset=0):
        if batch_size != sum(self.counts):
            raise ValueError("Expected 14 training windows per update")
        schedule = np.empty((steps, batch_size), dtype="<i8")
        for i in range(steps):
            rng = np.random.default_rng([seed, step_offset + i + 1])
            groups = [rng.choice(pool, n, replace=False) for pool, n in zip(self.pools, self.counts)]
            schedule[i] = rng.permutation(np.concatenate(groups))
        return schedule
