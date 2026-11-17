"""Polite HTTP client shared by all PakLex scrapers.

Implements the project-wide rate limiting, retry and user-agent rotation
rules so that every scraper behaves identically:

* 2-4 s random delay before every request
* 10-20 s pause after every 50 requests to the same domain
* new user agent every 20 requests, new Session every 500 requests
* ConnectionError -> wait 10 s, retry up to 3 times
* Timeout         -> retry once with doubled timeout
* HTTP 429        -> wait 60 s, retry once
* HTTP 403        -> rotate user agent, retry once, then skip
* HTTP 404        -> skip silently
* anything else   -> log traceback and skip

No request ever raises out of this class; failures return None.
"""

import logging
import os
import random
import time
from collections import defaultdict
from urllib.parse import urlparse

import requests

try:
    from fake_useragent import UserAgent
except ImportError:  # pragma: no cover - dependency is pinned, this is a safety net
    UserAgent = None

FALLBACK_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
]

# The spec asks for "text/html,application/xhtml+xml". The SHC portal answers
# that exact value with HTTP 406, so a standard browser-style */* fallback is
# appended; the preferred types are unchanged.
DEFAULT_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

LOGGER_NAME = "paklex"


def setup_logging(log_dir):
    """Configure the shared 'paklex' logger family.

    scraping_errors.log  <- WARNING and above from every module
    ocr_processing.log   <- everything from the 'paklex.ocr' logger
    console              <- INFO and above
    """
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger(LOGGER_NAME)
    if getattr(root, "_paklex_configured", False):
        return root
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    err = logging.FileHandler(os.path.join(log_dir, "scraping_errors.log"), encoding="utf-8")
    err.setLevel(logging.WARNING)
    err.setFormatter(fmt)
    root.addHandler(err)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(console)

    ocr = logging.getLogger(LOGGER_NAME + ".ocr")
    ocr_handler = logging.FileHandler(os.path.join(log_dir, "ocr_processing.log"), encoding="utf-8")
    ocr_handler.setLevel(logging.INFO)
    ocr_handler.setFormatter(fmt)
    ocr.addHandler(ocr_handler)

    root._paklex_configured = True
    return root


def _is_cloudflare_challenge(resp):
    if resp is None:
        return False
    if resp.headers.get("cf-mitigated") == "challenge":
        return True
    return resp.status_code in (403, 503) and b"Just a moment..." in resp.content[:2000]


class PoliteSession:
    def __init__(self, min_delay=2.0, max_delay=4.0, ua_rotate_every=20,
                 session_max_requests=500, domain_pause_every=50, logger=None):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.ua_rotate_every = ua_rotate_every
        self.session_max_requests = session_max_requests
        self.domain_pause_every = domain_pause_every
        self.log = logger or logging.getLogger(LOGGER_NAME + ".http")

        self._ua_source = None
        if UserAgent is not None:
            try:
                self._ua_source = UserAgent()
            except Exception as exc:  # fake_useragent can fail to load its data file
                self.log.warning("fake_useragent unavailable (%s); using built-in UA list", exc)

        self.total_requests = 0
        self.session_requests = 0
        self.domain_requests = defaultdict(int)
        self.domain_consecutive_403 = defaultdict(int)
        self.challenged_domains = set()    # domains answering with a Cloudflare JS challenge
        self.session = None
        self._new_session()

    # ------------------------------------------------------------------ setup
    def _random_ua(self):
        if self._ua_source is not None:
            try:
                return self._ua_source.random
            except Exception:
                pass
        return random.choice(FALLBACK_UAS)

    def rotate_user_agent(self):
        # A fresh UserAgent object per rotation, as required by the project rules.
        if UserAgent is not None:
            try:
                self._ua_source = UserAgent()
            except Exception:
                pass
        self.session.headers["User-Agent"] = self._random_ua()

    def _new_session(self):
        if self.session is not None:
            self.session.close()
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self.session.headers["User-Agent"] = self._random_ua()
        self.session_requests = 0

    def is_domain_blocked(self, url, threshold=3):
        """True once a domain has refused `threshold` requests in a row."""
        return self.domain_consecutive_403[urlparse(url).netloc] >= threshold

    # ------------------------------------------------------------- throttling
    def _before_request(self, url):
        domain = urlparse(url).netloc
        if self.total_requests:
            time.sleep(random.uniform(self.min_delay, self.max_delay))
        if self.domain_requests[domain] and self.domain_requests[domain] % self.domain_pause_every == 0:
            pause = random.uniform(10.0, 20.0)
            self.log.info("Pausing %.0fs after %d requests to %s", pause, self.domain_requests[domain], domain)
            time.sleep(pause)
        if self.session_requests >= self.session_max_requests:
            self._new_session()
        elif self.total_requests and self.total_requests % self.ua_rotate_every == 0:
            self.rotate_user_agent()
        self.total_requests += 1
        self.session_requests += 1
        self.domain_requests[domain] += 1

    # ---------------------------------------------------------------- request
    def request(self, method, url, timeout=30, **kwargs):
        """Perform a request under the project error-handling rules.

        Returns a requests.Response on success, otherwise None.
        """
        domain = urlparse(url).netloc
        connection_failures = 0
        timeout_retried = rate_limit_retried = forbidden_retried = False
        current_timeout = timeout

        while True:
            self._before_request(url)
            try:
                resp = self.session.request(method, url, timeout=current_timeout, **kwargs)
                resp.raise_for_status()
                self.domain_consecutive_403[domain] = 0
                return resp

            except requests.exceptions.Timeout:
                if timeout_retried:
                    self.log.warning("Timeout again after %ss, skipping: %s", current_timeout, url)
                    return None
                self.log.warning("Timeout after %ss, retrying with %ss: %s",
                                 current_timeout, current_timeout * 2, url)
                timeout_retried = True
                current_timeout *= 2

            except requests.exceptions.ConnectionError as exc:
                connection_failures += 1
                if connection_failures > 3:
                    self.log.error("Connection failed 3 retries, skipping: %s (%s)", url, exc)
                    return None
                self.log.warning("Connection error (attempt %d), retrying in 10s: %s (%s)",
                                 connection_failures, url, exc)
                time.sleep(10)

            except requests.exceptions.HTTPError as exc:
                resp = exc.response
                status = resp.status_code if resp is not None else None
                if status == 429:
                    if rate_limit_retried:
                        self.log.error("Still rate limited (429), moving on: %s", url)
                        return None
                    self.log.warning("Rate limited (429), sleeping 60s: %s", url)
                    rate_limit_retried = True
                    time.sleep(60)
                elif status == 403:
                    challenged = _is_cloudflare_challenge(resp)
                    if challenged:
                        self.challenged_domains.add(domain)
                    reason = ("Cloudflare JS challenge (needs a real browser; not bypassed)"
                              if challenged else "access denied")
                    if forbidden_retried:
                        self.domain_consecutive_403[domain] += 1
                        self.log.error("HTTP 403 %s, skipping: %s", reason, url)
                        return None
                    self.log.warning("HTTP 403 %s, rotating user agent and retrying once: %s", reason, url)
                    forbidden_retried = True
                    self.rotate_user_agent()
                elif status == 404:
                    self.log.debug("HTTP 404 not found: %s", url)
                    return None
                else:
                    self.log.error("HTTP %s for %s", status, url)
                    return None

            except Exception:
                self.log.exception("Unexpected error requesting %s", url)
                return None

    def get(self, url, timeout=30, **kwargs):
        return self.request("GET", url, timeout=timeout, **kwargs)

    def post(self, url, timeout=30, **kwargs):
        return self.request("POST", url, timeout=timeout, **kwargs)

    def close(self):
        if self.session is not None:
            self.session.close()
