"""K/V-aware HTTP router fronting several loom-serve processes.

A conversation key is the X-Session-Id header, else a hash of the first system
and first user message. A new key goes to the least loaded backend; a returning
key goes to the backend that served it, unless that backend has more than
--max-skew more in-flight requests than the other and the conversation is
estimated below --reprefill-tokens, in which case it moves to the less loaded one.
"""
import argparse
import hashlib
import http.client
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer",
              "upgrade", "proxy-authenticate", "proxy-authorization",
              "content-length"}
REFUSAL_CODES = (503, 429)
CHARS_PER_TOKEN = 4
CHAT_PATH = "/v1/chat/completions"
STATUS_PATH = "/router/status"

NEW = "new"
AFFINITY = "affinity"
SKEW_MOVE = "skew-move"
HOME_DOWN = "home-down"


@dataclass(frozen=True)
class Policy:
    max_skew: int
    reprefill_tokens: int
    token_scale: float


@dataclass(frozen=True)
class BackendView:
    inflight: int
    tokens: int
    healthy: bool


@dataclass(frozen=True)
class Placement:
    index: int
    reason: str


def load_of(view, policy):
    return view.inflight + view.tokens / policy.token_scale


def least_loaded(indices, views, policy):
    return min(indices, key=lambda i: (load_of(views[i], policy), i))


def place(home, tokens, views, policy):
    live = [i for i, v in enumerate(views) if v.healthy]
    pool = live or list(range(len(views)))
    if home is None:
        return Placement(least_loaded(pool, views, policy), NEW)
    if home not in pool:
        return Placement(least_loaded(pool, views, policy), HOME_DOWN)
    others = [i for i in pool if i != home]
    if not others:
        return Placement(home, AFFINITY)
    other = least_loaded(others, views, policy)
    skew = views[home].inflight - views[other].inflight
    if skew > policy.max_skew and tokens < policy.reprefill_tokens:
        return Placement(other, SKEW_MOVE)
    return Placement(home, AFFINITY)


def fallback_order(first, views, policy):
    rest = [i for i in range(len(views)) if i != first]
    rest.sort(key=lambda i: (not views[i].healthy, load_of(views[i], policy), i))
    return [first] + rest


def content_text(content):
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True)


def conversation_key(messages, session_id):
    if session_id:
        return "sid:" + session_id
    first = {}
    for message in messages:
        role = message.get("role")
        if role in ("system", "user"):
            first.setdefault(role, content_text(message.get("content", "")))
    blob = json.dumps([first.get("system"), first.get("user")])
    return "h:" + hashlib.sha256(blob.encode()).hexdigest()


def parse_chat(body, session_id):
    try:
        messages = json.loads(body)["messages"]
        if not isinstance(messages, list):
            return None, 0
        messages = [m for m in messages if isinstance(m, dict)]
    except (ValueError, KeyError, TypeError):
        return None, 0
    chars = sum(len(content_text(m.get("content", ""))) for m in messages)
    return conversation_key(messages, session_id), chars // CHARS_PER_TOKEN


class AffinityMap:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()

    def get(self, key):
        return self.entries.get(key)

    def put(self, key, index):
        self.entries[key] = index
        self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def __len__(self):
        return len(self.entries)


class Backend:
    def __init__(self, host, port, cooloff):
        self.host = host
        self.port = port
        self.cooloff = cooloff
        self.inflight = 0
        self.tokens = 0
        self.requests = 0
        self.errors = 0
        self.refusals = 0
        self.down_until = 0.0

    @property
    def name(self):
        return "%s:%d" % (self.host, self.port)

    def healthy(self):
        return self.down_until <= time.monotonic()

    def view(self):
        return BackendView(self.inflight, self.tokens, self.healthy())

    def mark_failed(self):
        self.errors += 1
        self.down_until = time.monotonic() + self.cooloff

    def mark_served(self):
        self.down_until = 0.0

    def snapshot(self):
        return {"backend": self.name, "inflight": self.inflight,
                "healthy": self.healthy(), "requests": self.requests,
                "errors": self.errors, "refusals": self.refusals}


class Router:
    def __init__(self, addresses, policy, capacity, timeout, cooloff):
        self.backends = [Backend(h, p, cooloff) for h, p in addresses]
        self.policy = policy
        self.affinity = AffinityMap(capacity)
        self.timeout = timeout
        self.lock = threading.Lock()

    def plan(self, key, tokens):
        with self.lock:
            views = [b.view() for b in self.backends]
            home = self.affinity.get(key) if key is not None else None
            first = place(home, tokens, views, self.policy).index
            return fallback_order(first, views, self.policy)

    def begin(self, index, tokens):
        with self.lock:
            backend = self.backends[index]
            backend.inflight += 1
            backend.tokens += tokens
            backend.requests += 1

    def end(self, index, tokens):
        with self.lock:
            backend = self.backends[index]
            backend.inflight -= 1
            backend.tokens -= tokens

    def record_failure(self, index):
        with self.lock:
            self.backends[index].mark_failed()

    def record_refusal(self, index):
        with self.lock:
            self.backends[index].refusals += 1

    def record_served(self, index, key):
        with self.lock:
            self.backends[index].mark_served()
            if key is not None:
                self.affinity.put(key, index)

    def status(self):
        with self.lock:
            return {"backends": [b.snapshot() for b in self.backends],
                    "affinity_size": len(self.affinity),
                    "affinity_capacity": self.affinity.capacity}


class Refusal:
    def __init__(self, response):
        self.status = response.status
        self.headers = response.getheaders()
        self.body = response.read()


def forwardable(headers):
    return [(k, v) for k, v in headers if k.lower() not in HOP_BY_HOP]


def send_request(backend, handler, body, timeout):
    conn = http.client.HTTPConnection(backend.host, backend.port, timeout=timeout)
    conn.putrequest(handler.command, handler.path, skip_host=True,
                    skip_accept_encoding=True)
    conn.putheader("Host", backend.name)
    for name, value in forwardable(handler.headers.items()):
        if name.lower() != "host":
            conn.putheader(name, value)
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    return conn, conn.getresponse()


def relay_response(handler, response):
    handler.send_response(response.status, response.reason)
    for name, value in forwardable(response.getheaders()):
        handler.send_header(name, value)
    length = response.getheader("Content-Length")
    if length is None:
        relay_chunked(handler, response)
        return
    handler.send_header("Content-Length", length)
    handler.end_headers()
    remaining = int(length)
    while remaining > 0:
        chunk = response.read1(min(65536, remaining))
        if not chunk:
            handler.close_connection = True
            return
        remaining -= len(chunk)
        handler.wfile.write(chunk)
        handler.wfile.flush()


def relay_chunked(handler, response):
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    while True:
        chunk = response.read1(65536)
        if not chunk:
            break
        handler.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
        handler.wfile.flush()
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def make_handler(router):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, code, body, headers=()):
            self.send_response(code)
            for name, value in forwardable(headers):
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, code, document):
            self.reply(code, json.dumps(document).encode(),
                       [("Content-Type", "application/json")])

        def route(self):
            if self.command == "GET" and self.path == STATUS_PATH:
                self.reply_json(200, router.status())
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            key, tokens = None, 0
            if self.command == "POST" and self.path == CHAT_PATH:
                key, tokens = parse_chat(body, self.headers.get("X-Session-Id"))
            order = router.plan(key, tokens)
            self.forward(order, body, key, tokens)

        def forward(self, order, body, key, tokens):
            refusal = None
            failures = []
            for index in order:
                backend = router.backends[index]
                router.begin(index, tokens)
                conn = None
                try:
                    conn, response = send_request(backend, self, body, router.timeout)
                    if response.status in REFUSAL_CODES:
                        router.record_refusal(index)
                        refusal = Refusal(response)
                    elif response.status >= 500:
                        response.read()
                        router.record_failure(index)
                        failures.append("%s: HTTP %d" % (backend.name, response.status))
                    else:
                        router.record_served(index, key)
                        self.relay(response)
                        return
                except (OSError, http.client.HTTPException) as error:
                    router.record_failure(index)
                    failures.append("%s: %s" % (backend.name, error))
                finally:
                    router.end(index, tokens)
                    if conn is not None:
                        conn.close()
            if refusal is not None:
                self.reply(refusal.status, refusal.body, refusal.headers)
            else:
                self.reply_json(502, {"error": "no backend served the request: "
                                      + "; ".join(failures)})

        def relay(self, response):
            try:
                relay_response(self, response)
            except (OSError, http.client.HTTPException):
                self.close_connection = True

        do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = route

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


def serve(router, host, port):
    return Server((host, port), make_handler(router))


def parse_address(text):
    host, _, port = text.rpartition(":")
    return host or "127.0.0.1", int(port)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listen", required=True, metavar="HOST:PORT")
    p.add_argument("--backend", action="append", required=True, metavar="HOST:PORT",
                   help="loom-serve address; repeat once per process")
    p.add_argument("--max-skew", type=int, default=2,
                   help="in-flight excess over the other backend beyond which a "
                        "small returning conversation may move (default 2)")
    p.add_argument("--reprefill-tokens", type=int, default=4096,
                   help="estimated conversation tokens below which moving a "
                        "conversation is accepted; tokens are estimated as "
                        "characters/4, not tokenized (default 4096)")
    p.add_argument("--affinity-capacity", type=int, default=10000,
                   help="conversations remembered, least recently used evicted "
                        "(default 10000)")
    p.add_argument("--timeout", type=float, default=600.0,
                   help="backend socket timeout in seconds (default 600)")
    p.add_argument("--cooloff", type=float, default=10.0,
                   help="seconds a failed backend is skipped (default 10)")
    p.add_argument("--token-scale", type=float, default=8192.0,
                   help="estimated in-flight prompt tokens that weigh as much as "
                        "one in-flight request in the load figure (default 8192)")
    return p.parse_args(argv)


def main():
    args = parse_args()
    policy = Policy(args.max_skew, args.reprefill_tokens, args.token_scale)
    router = Router([parse_address(b) for b in args.backend], policy,
                    args.affinity_capacity, args.timeout, args.cooloff)
    host, port = parse_address(args.listen)
    serve(router, host, port).serve_forever()


if __name__ == "__main__":
    main()
