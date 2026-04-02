from collections import OrderedDict


class BlendCache:
    """Simple chunk cache for first-stage CacheBlend simulation.

    This cache does exact segment matching only. Each segment is identified by the
    exact token sequence, and entries are evicted in LRU order among unlocked items.
    """

    def __init__(self, device, capacity, kv_size, node_id=None, instance_id=None):
        self.device = device
        self.capacity = int(capacity)
        self.kv_size = int(kv_size)
        self.node_id = node_id
        self.instance_id = instance_id
        self.entries = OrderedDict()
        self.total_requested_tokens = 0
        self.total_hit_tokens = 0

    def _make_key(self, token_ids):
        return tuple(int(t) for t in token_ids)

    def total_memory_usage(self):
        return sum(entry["size"] for entry in self.entries.values())

    def total_size(self):
        return sum(entry["tokens"] for entry in self.entries.values())

    def avail_size(self):
        return max(self.capacity - self.total_memory_usage(), 0)

    def need_size(self, size):
        return max(int(size) - self.avail_size(), 0)

    def evictable_size(self):
        return sum(
            entry["size"]
            for entry in self.entries.values()
            if entry["lock_ref"] == 0
        )

    def match_segments(self, segments):
        matched = []
        hit_tokens = 0
        for segment in segments:
            key = self._make_key(segment["token_ids"])
            entry = self.entries.get(key)
            if entry is None:
                continue
            self.entries.move_to_end(key)
            matched.append(
                {
                    "key": key,
                    "tokens": entry["tokens"],
                    "start": segment["start"],
                    "end": segment["end"],
                }
            )
            hit_tokens += entry["tokens"]
        return matched, hit_tokens

    def insert_segments(self, segments):
        added_bytes = 0
        inserted_keys = []
        for segment in segments:
            key = self._make_key(segment["token_ids"])
            inserted_keys.append(key)
            entry = self.entries.get(key)
            if entry is None:
                entry = {
                    "tokens": len(segment["token_ids"]),
                    "size": len(segment["token_ids"]) * self.kv_size,
                    "lock_ref": 0,
                }
                self.entries[key] = entry
                added_bytes += entry["size"]
            self.entries.move_to_end(key)
        return added_bytes, inserted_keys

    def lock_keys(self, keys):
        for key in keys:
            if key in self.entries:
                self.entries[key]["lock_ref"] += 1
                self.entries.move_to_end(key)

    def unlock_keys(self, keys):
        for key in keys:
            if key in self.entries and self.entries[key]["lock_ref"] > 0:
                self.entries[key]["lock_ref"] -= 1

    def evict(self, bytes_needed):
        freed = 0
        evicted_tokens = 0
        while freed < bytes_needed:
            victim_key = None
            victim = None
            for key, entry in self.entries.items():
                if entry["lock_ref"] == 0:
                    victim_key = key
                    victim = entry
                    break
            if victim_key is None:
                break
            self.entries.pop(victim_key)
            freed += victim["size"]
            evicted_tokens += victim["tokens"]
        return freed, evicted_tokens

    def record_request(self, requested_tokens, hit_tokens):
        self.total_requested_tokens += requested_tokens
        self.total_hit_tokens += hit_tokens

    def print_prefix_info(self):
        if self.total_requested_tokens != 0:
            print(
                f", CacheBlend Hit ratio {(self.total_hit_tokens / self.total_requested_tokens) * 100:.2f} %, "
                f"({self.total_hit_tokens} / {self.total_requested_tokens})",
                end="",
            )

    def return_prefix_info(self):
        return self.total_requested_tokens, self.total_hit_tokens
