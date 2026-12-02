import http.client
import json
import os
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router as rt

STREAM_EVENTS = 5


class MockBackend:
    def __init__(self, name):
        self.name = name
        self.delay = 0.0
        self.refuse_with = None
        self.hits = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def handler(self):
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def send_json(self, code, document):
                body = json.dumps(document).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send_json(200, {"backend": mock.name, "path": self.path})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                request = json.loads(self.rfile.read(length))
                mock.hits += 1
                if mock.refuse_with:
                    self.send_json(mock.refuse_with, {"backend": mock.name, "error": "refused"})
                    return
                time.sleep(mock.delay)
                if request.get("stream"):
                    self.stream()
                else:
                    self.send_json(200, {"backend": mock.name})

            def stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for i in range(STREAM_EVENTS):
                    chunk = ("data: %s-%d\n\n" % (mock.name, i)).encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                    time.sleep(0.02)
                self.wfile.write(b"0\r\n\r\n")

        return Handler

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def post_chat(port, user, system="sys", history=(), session=None, stream=False):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}] + list(history)
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Session-Id"] = session
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", rt.CHAT_PATH,
                 json.dumps({"model": "m", "messages": messages, "stream": stream}),
                 headers)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    return response.status, body


def served_by(port, *args, **kwargs):
    status, body = post_chat(port, *args, **kwargs)
    return status, json.loads(body).get("backend")


def padding(tokens):
    return [{"role": "assistant", "content": "x" * tokens * rt.CHARS_PER_TOKEN}]


POLICY = rt.Policy(max_skew=2, reprefill_tokens=100, token_scale=1000)


def views(*inflight, down=(), tokens=None):
    tokens = tokens or [0] * len(inflight)
    return [rt.BackendView(n, t, i not in down)
            for i, (n, t) in enumerate(zip(inflight, tokens))]


class PlacementPolicy(unittest.TestCase):
    CASES = [
        ("new key takes the idle backend", None, 50, views(3, 1), 1, rt.NEW),
        ("new key counts in-flight tokens as load", None, 50,
         views(1, 1, tokens=[5000, 0]), 1, rt.NEW),
        ("new key tie goes to the first backend", None, 50, views(2, 2), 0, rt.NEW),
        ("new key skips an unhealthy backend", None, 50, views(5, 0, down=(1,)), 0, rt.NEW),
        ("new key with every backend down still gets one", None, 50,
         views(4, 1, down=(0, 1)), 1, rt.NEW),
        ("returning key stays when loads are equal", 0, 50, views(2, 2), 0, rt.AFFINITY),
        ("returning key stays at skew equal to the limit", 0, 50,
         views(4, 2), 0, rt.AFFINITY),
        ("small returning key moves past the skew limit", 0, 50,
         views(5, 2), 1, rt.SKEW_MOVE),
        ("large returning key stays past the skew limit", 0, 100,
         views(9, 0), 0, rt.AFFINITY),
        ("key just under the token limit moves", 0, 99, views(9, 0), 1, rt.SKEW_MOVE),
        ("returning key stays when its home is the lighter one", 1, 10,
         views(9, 0), 1, rt.AFFINITY),
        ("returning key leaves an unhealthy home", 0, 5000,
         views(0, 9, down=(0,)), 1, rt.HOME_DOWN),
        ("returning key stays when the other backend is down", 0, 10,
         views(9, 0, down=(1,)), 0, rt.AFFINITY),
        ("returning key with every backend down is placed by load", 0, 10,
         views(9, 0, down=(0, 1)), 1, rt.SKEW_MOVE),
    ]

    def test_cases(self):
        for name, home, tokens, state, index, reason in self.CASES:
            with self.subTest(name):
                self.assertEqual(rt.place(home, tokens, state, POLICY),
                                 rt.Placement(index, reason))

    def test_fallback_order_prefers_healthy_then_light(self):
        state = views(0, 3, 1, down=(0,))
        self.assertEqual(rt.fallback_order(1, state, POLICY), [1, 2, 0])


class ConversationKey(unittest.TestCase):
    def key(self, history, session=None, system="s", user="u"):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}] + history
        return rt.conversation_key(messages, session)

    def test_history_growth_keeps_key(self):
        self.assertEqual(self.key([]), self.key(padding(10)))

    def test_first_user_message_distinguishes(self):
        self.assertNotEqual(self.key([], user="a"), self.key([], user="b"))

    def test_session_header_wins(self):
        self.assertEqual(self.key([], session="x", user="a"),
                         self.key(padding(5), session="x", user="b"))

    def test_token_estimate_is_chars_over_four(self):
        body = json.dumps({"messages": [{"role": "user", "content": "x" * 400}]})
        self.assertEqual(rt.parse_chat(body, None)[1], 100)

    def test_affinity_map_evicts_least_recently_used(self):
        affinity = rt.AffinityMap(2)
        affinity.put("a", 0)
        affinity.put("b", 1)
        affinity.get("a")
        affinity.put("c", 0)
        affinity.put("a", 0)
        self.assertEqual((affinity.get("b"), affinity.get("a"), len(affinity)),
                         (None, 0, 2))


class RouterTestCase(unittest.TestCase):
    max_skew = 1
    reprefill_tokens = 100

    def setUp(self):
        self.a, self.b = MockBackend("A"), MockBackend("B")
        policy = rt.Policy(self.max_skew, self.reprefill_tokens, 8192)
        self.router = rt.Router([("127.0.0.1", self.a.port), ("127.0.0.1", self.b.port)],
                                policy, capacity=100, timeout=10, cooloff=60)
        self.server = rt.serve(self.router, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.a.stop()
        self.b.stop()

    def backend_index(self, name):
        return 0 if name == "A" else 1

    def load(self, name, amount):
        self.router.backends[self.backend_index(name)].inflight += amount


class Placement(RouterTestCase):
    def test_new_conversations_spread_across_backends(self):
        self.a.delay = self.b.delay = 0.3
        with ThreadPoolExecutor(4) as pool:
            futures = []
            for i in range(4):
                futures.append(pool.submit(served_by, self.port, "q%d" % i))
                time.sleep(0.05)
            names = sorted(f.result()[1] for f in futures)
        self.assertEqual(names, ["A", "A", "B", "B"])

    def test_returning_conversation_sticks_as_history_grows(self):
        first = served_by(self.port, "hello")[1]
        for turns in range(1, 4):
            self.assertEqual(served_by(self.port, "hello", history=padding(turns))[1], first)
        self.assertEqual(self.router.status()["affinity_size"], 1)

    def test_session_header_overrides_content_hash(self):
        home = served_by(self.port, "same", session="s1")[1]
        other = "B" if home == "A" else "A"
        self.router.affinity.put("sid:s2", self.backend_index(other))
        self.assertEqual(served_by(self.port, "same", session="s2")[1], other)
        self.assertEqual(served_by(self.port, "different", session="s1")[1], home)

    def test_skew_moves_a_small_returning_conversation(self):
        home = served_by(self.port, "small")[1]
        self.load(home, 5)
        moved = served_by(self.port, "small", history=padding(10))[1]
        self.assertNotEqual(moved, home)
        self.load(home, -5)
        self.assertEqual(served_by(self.port, "small", history=padding(10))[1], moved)

    def test_skew_keeps_a_large_returning_conversation(self):
        home = served_by(self.port, "large")[1]
        self.load(home, 5)
        kept = served_by(self.port, "large", history=padding(4000))[1]
        self.assertEqual(kept, home)


class Failures(RouterTestCase):
    def test_connection_error_fails_over_and_marks_unhealthy(self):
        self.a.stop()
        for i in range(4):
            self.assertEqual(served_by(self.port, "d%d" % i), (200, "B"))
        health = [b["healthy"] for b in self.router.status()["backends"]]
        self.assertEqual(health, [False, True])

    def test_5xx_other_than_503_is_retried_elsewhere(self):
        self.a.refuse_with = 500
        self.router.affinity.put(rt.conversation_key(
            [{"role": "user", "content": "e"}], None), 0)
        self.assertEqual(served_by(self.port, "e", system="x"), (200, "B"))
        self.assertEqual(self.a.hits + self.b.hits, 2)
        self.assertFalse(self.router.status()["backends"][0]["healthy"])

    def test_503_is_retried_on_the_other_backend(self):
        self.a.refuse_with = 503
        for i in range(3):
            self.assertEqual(served_by(self.port, "r%d" % i), (200, "B"))
        self.assertTrue(self.router.status()["backends"][0]["healthy"])

    def test_429_is_retried_on_the_other_backend(self):
        self.b.refuse_with = 429
        for i in range(3):
            self.assertEqual(served_by(self.port, "t%d" % i), (200, "A"))

    def test_refusal_reaches_the_client_only_when_both_refuse(self):
        self.a.refuse_with = self.b.refuse_with = 503
        status, body = post_chat(self.port, "both")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["error"], "refused")

    def test_all_backends_down_names_each_backend(self):
        self.a.stop()
        self.b.stop()
        status, body = post_chat(self.port, "none")
        self.assertEqual(status, 502)
        message = json.loads(body)["error"]
        self.assertIn("127.0.0.1:%d" % self.a.port, message)
        self.assertIn("127.0.0.1:%d" % self.b.port, message)


class PassThrough(RouterTestCase):
    def test_stream_chunks_arrive_in_order_from_one_backend(self):
        status, body = post_chat(self.port, "s", stream=True)
        self.assertEqual(status, 200)
        events = [line for line in body.decode().split("\n") if line]
        self.assertEqual([int(e.rsplit("-", 1)[1]) for e in events],
                         list(range(STREAM_EVENTS)))
        self.assertEqual(len({e.split(": ")[1][0] for e in events}), 1)

    def test_get_paths_go_to_a_backend_unchanged(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/v1/models")
        self.assertEqual(json.loads(conn.getresponse().read())["path"], "/v1/models")
        conn.close()

    def test_router_status_reports_backends_and_affinity(self):
        served_by(self.port, "x")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", rt.STATUS_PATH)
        status = json.loads(conn.getresponse().read())
        conn.close()
        self.assertEqual(sum(b["requests"] for b in status["backends"]), 1)
        self.assertEqual(status["affinity_size"], 1)
        self.assertEqual({"backend", "inflight", "healthy", "requests", "errors",
                          "refusals"}, set(status["backends"][0]))


class Concurrency(RouterTestCase):
    def test_64_simultaneous_clients_all_answered(self):
        self.a.delay = self.b.delay = 0.05
        with ThreadPoolExecutor(64) as pool:
            results = list(pool.map(lambda i: served_by(self.port, "c%d" % i), range(64)))
        self.assertTrue(all(status == 200 for status, _ in results))
        self.assertEqual({name for _, name in results}, {"A", "B"})
        self.assertEqual(self.a.hits + self.b.hits, 64)
        self.assertEqual([b["inflight"] for b in self.router.status()["backends"]], [0, 0])


if __name__ == "__main__":
    unittest.main()
