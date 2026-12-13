"""Per-request elastic vision with an in-memory encoder pipe and a stand-in expert cache."""
import contextlib
import io
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ClientGone, Service, Vision
from serve.test_vision_cache import EncoderPipe, picture
from serve.test_vram import VramEngine


class VisionRelease(unittest.TestCase):
    def setUp(self):
        self.v = Vision({"exe": "gpu-reader", "cpu_exe": "cpu-reader", "model": "t", "mmproj": "m",
                         "gpu": True, "elastic": True, "elastic_release": True, "gpu_min_tokens": 700,
                         "max_tokens": 1024})
        self.addCleanup(self.v.shutdown)
        self.pipe = EncoderPipe(self.v.dir)
        self.starts = []

        def start():
            self.starts.append(self.v.spawn[0][0])
            self.v.proc = SimpleNamespace(stdin=self.pipe, stdout=self.pipe, poll=lambda: None)
            self.v.stopped = False

        self.v._start_reader = start
        self.v.close = lambda: setattr(self.v, "proc", None)
        tok = ByteTokenizer()
        self.engine = VramEngine(tok)
        self.engine.loaded = True
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")), vision=self.v)
        self.svc.free_vram_mib = lambda: None
        self.addCleanup(self.svc.drop_embeddings)
        self.v.load = lambda src: picture(int(src))    # malformed headers count as max_tokens
        sleep = mock.patch("serve.server.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def prepare(self, *sources, cancel=None):
        self.svc.drop_embeddings()
        parts = [{"type": "image", "source": str(src)} for src in sources]
        return self.svc.prepare([{"role": "user", "content": parts}], None, {}, max_new=8, cancel=cancel)

    def released(self):
        self.assertFalse(self.v.alive())
        self.assertFalse(self.svc.vision_held)
        self.assertEqual(self.engine.calls, [2048, 0])

    def test_release_before_prompt(self):
        ids, thinking, limit = self.prepare(1)
        self.released()
        generate = self.engine.generate

        def prompt(*args, **kwargs):
            self.released()
            self.assertTrue(kwargs["embeddings"].is_file())
            return generate(*args, **kwargs)

        with mock.patch.object(self.engine, "generate", side_effect=prompt) as run:
            list(self.svc.run(ids, thinking, None, limit, {}, threading.Event()))
            run.assert_called_once()

    def test_encode_error(self):
        self.pipe.fail_at = 1
        with self.assertRaisesRegex(ValueError, "injected encoding error"):
            self.prepare(1)
        self.released()

    def test_hang_up_between_pictures(self):
        cancel = threading.Event()
        self.pipe.flush = cancel.set
        with self.assertRaises(ClientGone):
            self.prepare(1, 2, cancel=cancel)
        self.assertEqual(self.pipe.calls, 1)
        self.released()

    def test_cached_pictures_need_no_reader_or_resize(self):
        self.prepare(1)
        self.released()
        self.engine.calls.clear()
        self.prepare(1, 1)
        self.assertEqual(self.starts, ["gpu-reader"])
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.pipe.calls, 1)

    def test_threshold_counts_only_new_pictures_and_resets_each_turn(self):
        from PIL import Image

        def png(src):
            data = io.BytesIO()
            Image.new("L", (32 * int(src) + 1, 320)).save(data, "PNG")
            return data.getvalue()

        self.v.load = png
        self.prepare(69, 69)                          # one encode, 690 tokens
        self.assertEqual(self.starts, ["cpu-reader"])
        self.assertEqual(self.engine.calls, [])
        self.prepare(69, 1)                           # 10 new tokens
        self.assertEqual(self.engine.calls, [])
        self.prepare(30, 40)                          # 300 + 400, exactly the threshold
        self.released()
        self.prepare(2)
        self.assertEqual(self.starts, ["cpu-reader", "cpu-reader", "gpu-reader", "cpu-reader"])
        self.assertEqual(self.engine.calls, [2048, 0])

    def test_tool_and_user_pictures_share_one_turn(self):
        self.v.gpu_min_tokens = 2048
        messages = [{"role": role, "content": [{"type": "image", "source": src}]}
                    for role, src in (("user", "1"), ("tool", "2"))]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.svc.prepare(messages, None, {})
        self.released()
        self.assertEqual(self.starts, ["gpu-reader"])
        self.assertEqual(self.pipe.calls, 2)
        self.assertRegex(log.getvalue(), r"GPU, 2 picture.*2048 estimated tokens.*shrink .*start .*encode .*stop \+ grow")
        self.svc.drop_embeddings()
        self.svc.prepare(messages, None, {})
        self.assertEqual(self.starts, ["gpu-reader"])
        self.released()

    def test_tool_error_is_omitted_and_releases(self):
        self.pipe.fail_at = 1
        messages = [{"role": "tool", "content": [{"type": "image", "source": "1"}]}]
        self.svc.prepare(messages, None, {})
        self.released()
        self.assertIn("image omitted", messages[0]["content"][0]["text"])

    def test_defaults_keep_reader_until_idle(self):
        v = Vision({"exe": "gpu-reader", "cpu_exe": "cpu-reader", "model": "t", "mmproj": "m",
                    "gpu": True, "elastic": True})
        self.addCleanup(v.shutdown)
        self.assertEqual((v.elastic_release, v.gpu_min_tokens), (False, 0))
        self.v.elastic_release, self.v.gpu_min_tokens = v.elastic_release, v.gpu_min_tokens
        self.prepare(1)
        self.prepare(2)
        self.assertTrue(self.v.alive())
        self.assertEqual(self.starts, ["gpu-reader"])
        self.assertEqual(self.engine.calls, [2048])

    def test_loan_ends_with_the_engine(self):
        with mock.patch.object(self.engine, "vram", side_effect=ValueError("grow refused")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.svc.vision_held = True
            self.assertEqual(self.svc._vision_idle_down(), "down")
            self.assertTrue(self.svc.vision_held)      # a live engine is asked again
            self.engine.loaded = False
            self.svc._vision_idle_down()
        self.assertFalse(self.svc.vision_held)
        self.assertEqual(self.svc._vision_idle_down(), "nothing")

    def test_idle_retries_failed_grow(self):
        resize = self.engine.vram

        def fail_once(reserve):
            if reserve == 0:
                raise ValueError("grow refused")
            return resize(reserve)

        with mock.patch.object(self.engine, "vram", side_effect=fail_once), contextlib.redirect_stdout(io.StringIO()) as log:
            self.prepare(1)
        self.assertIn("grow refused", log.getvalue())
        self.assertTrue(self.svc.vision_held)
        self.assertFalse(self.v.alive())
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.released()
