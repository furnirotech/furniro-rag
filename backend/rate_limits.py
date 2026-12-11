import time
from collections import deque

class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self.max = max_requests
        self.window = window_seconds
        self.hits: dict[str, deque] = {}


    def allow(self, key: str) -> bool:
        now = time.monotonic() # Con monotonic, no afecta el cambio del reloj del server

        bucket = self.hits.get(key)
        if bucket is None:
            bucket = self.hits[key] = deque()

        while bucket and now - bucket[0] >= self.window:
                bucket.popleft()

        if len(bucket) >= self.max:
            return False

        bucket.append(now)
        return True
