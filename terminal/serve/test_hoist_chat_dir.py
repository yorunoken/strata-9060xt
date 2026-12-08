"""STRATA_HOIST_CHAT_DIR: Codex desktop's per-chat folder leaves its leading instructions, so new chats share the
engine's root checkpoint (the end of the system block)."""
import os
from pathlib import Path
import unittest
from unittest import mock

from serve import responses
from serve.frontend import ChatTemplate, hoist_chat_dirs, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

HEAD = "You are Codex.\n" * 50
APP = ("<app-context>\n### Projectless Chat\nUse {d}/outputs only for user-facing deliverables. Link only files "
       "from {d}/outputs.\n" + "Long app instructions.\n" * 200 + "</app-context>")
ROLE = "<multi_agent_role>You are the primary agent.</multi_agent_role>"


def chat(folder: str, user: str = "hey") -> dict:
    return {"messages": [{"role": "system", "content": HEAD},
                         {"role": "developer", "content": APP.format(d=folder)},
                         {"role": "developer", "content": ROLE},
                         {"role": "user", "content": f"# AGENTS.md instructions\n\nBe brief.\n<cwd>{folder}</cwd>"},
                         {"role": "developer", "content": "<time>Europe/Istanbul</time>"},
                         {"role": "user", "content": f"{user} (see {folder}/outputs)"}]}


A = "/home/u/Documents/Codex/2026-12-06/how-s-your-night-going"
B = "/home/u/Documents/Codex/2026-12-06/hi-2"
OLD = "/home/u/Documents/Codex/2026-10-31/wh"


def common(a, b) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


class HoistChatDir(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.service = Service(MockEngine(self.tok, "ok"), self.tok,
                               ChatTemplate(Path(__file__).with_name("chat_template.jinja")))

    def prompt(self, req):
        messages, tools, kwargs = openai_to_messages(req)
        return messages, self.service.encode_prompt(messages, tools, kwargs)

    def root(self, ids) -> int:
        """Where the engine's root checkpoint sits: the first turn boundary after the start."""
        return ids.index(self.tok.encode("<|im_start|>", parse_special=True)[0], 1)

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_HOIST_CHAT_DIR", None)
            messages, _ = self.prompt(chat(A))
        self.assertEqual([m["role"] for m in messages], ["system", "user", "user", "user", "user", "user"])
        self.assertEqual(messages[1]["content"], APP.format(d=A))

    def test_new_chats_share_the_root_checkpoint(self):
        with mock.patch.dict(os.environ, {"STRATA_HOIST_CHAT_DIR": "1"}):
            ma, pa = self.prompt(chat(A))
            mb, pb = self.prompt(chat(B))
        system = ma[0]["content"]
        self.assertEqual(system, mb[0]["content"])
        self.assertEqual(system, HEAD + "\n\n" + APP.format(d="$CHAT_DIR") + "\n\n" + ROLE)
        self.assertEqual(ma[1], {"role": "user", "content": f"($CHAT_DIR above is this chat's folder: {A})"})
        # user messages are the client's words: never rewritten; a later developer message stays in place
        self.assertEqual(ma[2]["content"], f"# AGENTS.md instructions\n\nBe brief.\n<cwd>{A}</cwd>")
        self.assertEqual(ma[3], {"role": "user", "content": "<time>Europe/Istanbul</time>"})
        self.assertEqual(ma[4]["content"], f"hey (see {A}/outputs)")
        # the whole system block is shared, so the next new chat resumes from the root checkpoint at its end
        self.assertEqual(self.root(pa), self.root(pb))
        self.assertGreater(self.root(pa), len(HEAD) + len(APP))
        self.assertGreater(common(pa, pb), self.root(pa))

    def test_same_chat_is_stable_across_turns(self):
        with mock.patch.dict(os.environ, {"STRATA_HOIST_CHAT_DIR": "1"}):
            first = self.prompt(chat(A))[1]
            req = chat(A)
            req["messages"] += [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "more"}]
            second = self.prompt(req)[1]
        self.assertGreaterEqual(common(first, second), len(first) - 20)

    def test_folders_share_one_name_across_messages(self):
        messages = [{"role": "system", "content": f"a {A}/x b {OLD} c /home/u/Documents/Codex/notes.txt d {A}"},
                    {"role": "system", "content": f"e {OLD}"},
                    {"role": "user", "content": f"hi {A}"},
                    {"role": "system", "content": f"late {A}"}]
        with mock.patch.dict(os.environ, {"STRATA_HOIST_CHAT_DIR": "1"}):
            out = hoist_chat_dirs(messages)
        self.assertEqual(out, [
            {"role": "system", "content": "a $CHAT_DIR/x b $CHAT_DIR_2 c /home/u/Documents/Codex/notes.txt d $CHAT_DIR"
                                          "\n\ne $CHAT_DIR_2"},
            {"role": "user", "content": f"(The folders named above: $CHAT_DIR is {A}\n$CHAT_DIR_2 is {OLD})"},
            {"role": "user", "content": f"hi {A}"},
            {"role": "system", "content": "late $CHAT_DIR"}])

    def test_unchanged_without_a_folder_or_with_one_already_named(self):
        plain = [{"role": "system", "content": "no folder"}, {"role": "system", "content": "here"},
                 {"role": "user", "content": f"only the user says {A}"}]
        named = [{"role": "system", "content": "$CHAT_DIR is used here"}, {"role": "system", "content": A},
                 {"role": "user", "content": "hi"}]
        with mock.patch.dict(os.environ, {"STRATA_HOIST_CHAT_DIR": "1"}):
            self.assertIs(hoist_chat_dirs(plain), plain)
            self.assertIs(hoist_chat_dirs(named), named)

    def test_responses_path(self):
        req = {"instructions": HEAD, "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": APP.format(d=A)}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"look at {A}"}]}]}

        def texts(messages):
            return [m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"])
                    for m in messages]
        os.environ.pop("STRATA_HOIST_CHAT_DIR", None)
        self.assertEqual(texts(responses.input_messages(req)), [HEAD + "\n\n" + APP.format(d=A), f"look at {A}"])
        with mock.patch.dict(os.environ, {"STRATA_HOIST_CHAT_DIR": "1"}):
            on = texts(responses.input_messages(req))
        self.assertEqual(on, [HEAD + "\n\n" + APP.format(d="$CHAT_DIR"),
                              f"($CHAT_DIR above is this chat's folder: {A})", f"look at {A}"])


if __name__ == "__main__":
    unittest.main()
