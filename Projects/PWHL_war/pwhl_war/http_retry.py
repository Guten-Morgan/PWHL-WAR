"""Shared requests session that waits out short stats-API outages."""

import logging

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)


class SpacedRetry(Retry):
    """Wait 30 s, then 1, 2 and 4 min, so a restarting server can recover."""

    DELAYS = (30, 60, 120, 240)

    def get_backoff_time(self) -> float:
        n = len(self.history)
        if not n:
            return 0
        wait = self.DELAYS[n - 1]
        last = self.history[-1]
        log.warning("Request failed (%s); retry %d/%d in %ss",
                    last.status or last.error, n, len(self.DELAYS), wait)
        return wait


def retrying_session() -> requests.Session:
    """Session that retries connection errors, timeouts, 429 and 5xx on GET."""
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (compatible; PWHL-WAR/1.0)"
    session.mount("https://", HTTPAdapter(max_retries=SpacedRetry(
        total=len(SpacedRetry.DELAYS),
        status_forcelist=(429, 500, 502, 503, 504),
        raise_on_status=False,  # leave the final error to raise_for_status()
    )))
    return session
