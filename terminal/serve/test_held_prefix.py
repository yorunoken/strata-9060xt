"""held_prefix: the next prompt keeps the ids the engine ran where their text is the prompt's; plain_prose_ids: the tokens
an engine wrote after a STOP that a wrapped-up thinking can take (serve/server_parts/base.py).

    python -m pytest serve/test_held_prefix.py
"""
from __future__ import annotations

import re
import sys
import unittest
from array import array
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.server_parts.base import held_prefix, plain_prose_ids  # noqa: E402

END = 300


class Tok:
    """Bytes are ids 0-255; "!:" is one token (301) the canonical encoding always uses; <|im_end|> is a special (300)."""
    PIECES = {END: b"<|im_end|>", 301: b"!:", 302: b"\xe2\x80", 303: b"\x94"}   # 302 + 303: an em dash split in two
    token_types = [1] * 300 + [3, 1, 1, 1]

    def token_bytes(self, i):
        return self.PIECES.get(i) or bytes([i])

    def encode(self, text):
        ids = []
        for part in re.split(r"(<\|im_end\|>|!:)", text):
            if part == "<|im_end|>":
                ids.append(END)
            elif part == "!:":
                ids.append(301)
            else:
                ids.extend(part.encode("utf-8"))
        return ids

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8")


class HeldPrefix(unittest.TestCase):
    tok = Tok()

    def stream(self, prompt, reply_ids):
        return array("i", self.tok.encode(prompt) + reply_ids)

    def test_a_sampled_split_is_kept(self):
        prompt = "user: hi<|im_end|>assistant: "
        reply = list(b"so {!") + list(b":") + list(b" x}")          # the model wrote '!' ':' where the tokenizer writes '!:'
        held = self.stream(prompt, reply)
        text = prompt + "so {!: x}<|im_end|>user: ok<|im_end|>"
        canon = self.tok.encode(text)
        self.assertNotEqual(canon[:len(held)], list(held))
        out = held_prefix(self.tok, canon, [held])
        self.assertEqual(out[:len(held)], list(held))                # all of the held stream, so nothing is read again
        self.assertEqual(self.tok.decode(out), text)
        self.assertEqual(out[len(held)], END)                        # the special after it as the canonical ids have it

    def test_the_splice_stops_where_the_text_does(self):
        prompt = "q<|im_end|>"
        held = self.stream(prompt, list(b"a!") + list(b":b") + list(b"cdef"))
        text = prompt + "a!:bcXYZ<|im_end|>"
        canon = self.tok.encode(text)
        out = held_prefix(self.tok, canon, [held])
        self.assertEqual(self.tok.decode(out), text)
        self.assertEqual(out[:len(prompt) - 9 + 5], list(held[:len(prompt) - 9 + 5]))   # through "a!" ":" "b" "c"
        self.assertEqual(out[len(prompt) - 9 + 5:], self.tok.encode("XYZ<|im_end|>"))

    def test_nothing_to_gain_leaves_the_ids(self):
        text = "user: hi<|im_end|>assistant: plain<|im_end|>"
        canon = self.tok.encode(text)
        self.assertIs(held_prefix(self.tok, canon, []), canon)
        self.assertIs(held_prefix(self.tok, canon, [array("i", canon[:20])]), canon)      # already held whole
        other = self.stream("user: bye<|im_end|>", list(b"x!") + list(b":"))
        self.assertIs(held_prefix(self.tok, canon, [other]), canon)                         # another conversation

    def test_the_stream_reaching_furthest_wins(self):
        prompt = "p<|im_end|>"
        short = self.stream(prompt, list(b"!") + list(b":"))
        long = self.stream(prompt, list(b"!") + list(b":") + list(b"zz!") + list(b":"))
        text = prompt + "!:zz!:<|im_end|>"
        out = held_prefix(self.tok, self.tok.encode(text), [long, short])
        self.assertEqual(out[:len(long)], list(long))
        self.assertEqual(self.tok.decode(out), text)

    def test_a_short_split_cannot_displace_a_longer_exact_match(self):
        canon = self.tok.encode("p!:continued")
        split = self.stream("p", list(b"!:x"))
        for exact in (array("i", canon[:-1]), array("i", canon[:-1] + [END])):
            for streams in ([exact, split], [split, exact]):
                self.assertIs(held_prefix(self.tok, canon, streams), canon)

    def test_compare_text_reached_even_when_a_split_adds_tokens(self):
        canon = self.tok.encode("p!:!:!:ok")
        exact = array("i", canon[:-1])
        split = self.stream("p", list(b"!:!:!:x"))
        self.assertIs(held_prefix(self.tok, canon, [exact, split]), canon)

    def test_comparison_stops_at_the_first_different_text(self):
        class CountingTok(Tok):
            calls = 0

            def token_bytes(self, i):
                self.calls += 1
                return super().token_bytes(i)

        tok = CountingTok()
        canon = tok.encode("p!:" + "a" * 5000)
        other = self.stream("p", list(b"!x") + [97] * 5000)
        self.assertIs(held_prefix(tok, canon, [other]), canon)
        self.assertLess(tok.calls, 10)


class PlainProse(unittest.TestCase):
    tok = Tok()

    def test_prose_is_taken(self):
        self.assertTrue(plain_prose_ids(self.tok, list(b"OK.\n\nExecuting.")))
        self.assertTrue(plain_prose_ids(self.tok, [302, 303]))                    # the whole character

    def test_anything_else_is_not(self):
        self.assertFalse(plain_prose_ids(self.tok, list(b"OK.") + [302]))         # half a character
        self.assertFalse(plain_prose_ids(self.tok, list(b"OK.") + [END]))         # a special token
        self.assertFalse(plain_prose_ids(self.tok, list(b"go </th")))             # the start of a tag
        self.assertFalse(plain_prose_ids(self.tok, list(b"OK."), stop_ids={ord(".")}))


if __name__ == "__main__":
    unittest.main()
