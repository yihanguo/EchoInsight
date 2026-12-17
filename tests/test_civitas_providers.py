"""Exercise real request builders and response validators without any network access."""
import io
import json
import os
import unittest
from unittest.mock import patch

from echoinsight.civitas import providers


def envelope(provider, raw):
    if provider in ("openai", "grok"):
        content = [{"type": "output_text", "text": raw}]
        return {"status": "completed", "output": [
            {"type": "reasoning"}, {"type": "message", "role": "assistant", "content": content}]}
    if provider == "anthropic":
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": raw}]}
    return {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]}


class ProviderTests(unittest.TestCase):
    def setUp(self):
        keys = ["OPENAI", "ANTHROPIC", "DASHSCOPE", "DEEPSEEK", "XAI",
                "MODELSCOPE", "BIGMODEL", "ARK"]
        env = {key + "_API_KEY": "dummy-credential" for key in keys}
        env["DASHSCOPE_BASE_URL"] = "https://w123.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/"
        env["ECHO_GPT_MODEL"] = "profile-model"
        ctx = patch.dict(os.environ, env, clear=True)
        ctx.start()
        self.addCleanup(ctx.stop)
        connection = patch.object(providers.http.client, "HTTPSConnection")
        self.https = connection.start()
        self.addCleanup(connection.stop)
        self.client = self.https.return_value
        self.events = []

    def model(self, provider, name="fixture"):
        return providers.make_model(provider, name, lambda event, **meta: self.events.append((event, meta)))

    def run_call(self, model, body, code=200):
        reply = io.BytesIO(json.dumps(body).encode() if isinstance(body, dict) else body)
        reply.status = code
        self.client.getresponse.return_value = reply
        return model.generate("discovery", "Extract features", {"record": "private-text"})

    def test_routes(self):
        expected = {
            "openai": ("api.openai.com", "/v1/responses"),
            "anthropic": ("api.anthropic.com", "/v1/messages"),
            "qwen": ("w123.ap-southeast-1.maas.aliyuncs.com", "/compatible-mode/v1/chat/completions"),
            "deepseek": ("api.deepseek.com", "/chat/completions"),
            "grok": ("api.x.ai", "/v1/responses"),
            "legacy": ("api-inference.modelscope.cn", "/v1/chat/completions"),
        }
        for provider, (host, path) in expected.items():
            with self.subTest(provider=provider):
                model = self.model(provider, None if provider in ("openai", "legacy") else "fixture")
                body = envelope(provider, '{"features":[]}')
                body["usage"] = {"prompt_tokens": 10, "completion_tokens": 3}
                self.assertEqual(self.run_call(model, body), {"features": []})
                self.assertEqual(self.https.call_args.args, (host,))
                method, target, data, headers = self.client.request.call_args.args
                self.assertEqual((method, target), ("POST", path))
                request = json.loads(data)
                self.assertEqual(request["model"], model.model_id)
                self.assertNotIn("tools", request)
                if provider == "anthropic":
                    self.assertEqual(headers["x-api-key"], "dummy-credential")
                    self.assertNotIn("Authorization", headers)
                    self.assertIn("system", request)
                else:
                    self.assertEqual(headers["Authorization"], "Bearer dummy-credential")
                self.assertEqual("thinking" in request, provider in ("deepseek", "legacy"))
                self.assertEqual("enable_thinking" in request, provider in ("qwen", "legacy"))
                if provider in ("openai", "grok"):
                    self.assertIs(request["store"], False)
                start, end = self.events[-2:]
                self.assertEqual(start[1]["request_sha256"], end[1]["request_sha256"])
                self.assertEqual((end[1]["input_tokens"], end[1]["output_tokens"]), (10, 3))
        self.assertNotIn("private-text", repr(self.events))
        self.assertNotIn("dummy-credential", repr(self.events))

    def test_reject_invalid_json(self):
        for raw in ("", "  ", "[]", "null", "{} trailing", "```json {} ```",
                    '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(RuntimeError):
                self.run_call(self.model("deepseek"), envelope("deepseek", raw))
        self.assertEqual(self.events[-1][1]["status"], "invalid_json")

    def test_reject_nonterminal_refusal_and_tools(self):
        refusal = envelope("openai", "{}")
        refusal["output"][1]["content"].append({"type": "refusal"})
        tool_call = envelope("qwen", "{}")
        tool_call["choices"][0]["message"]["tool_calls"] = [{"id": "bad"}]
        mixed = envelope("grok", "{}")
        mixed["output"].append({"type": "function_call"})
        for provider, body, status in [
            ("openai", refusal, "refused"), ("grok", mixed, "unexpected_action"),
            ("qwen", tool_call, "unexpected_action"),
            ("anthropic", dict(envelope("anthropic", "{}"), stop_reason="max_tokens"), "incomplete"),
            ("deepseek", {"choices": []}, "invalid_envelope"),
            ("openai", b"non-JSON", "invalid_envelope"),
        ]:
            with self.subTest(provider=provider), self.assertRaisesRegex(RuntimeError, status):
                self.run_call(self.model(provider), body)
            self.assertEqual(self.events[-1][1]["status"], status)

    def test_http_failure_is_redacted_and_never_redirects(self):
        with self.assertRaisesRegex(RuntimeError, "http_307"):
            self.run_call(self.model("anthropic"), b"private-text", 307)
        self.client.request.assert_called_once()
        self.client.request.side_effect = TimeoutError("dummy-credential")
        with self.assertRaisesRegex(RuntimeError, "timeout") as error:
            self.run_call(self.model("anthropic"), {})
        self.assertNotIn("dummy-credential", repr(self.events) + str(error.exception))
        self.assertNotIn("private-text", repr(self.events))

    def test_configuration_fails_closed(self):
        self.assertIsNone(self.model("local", None))
        self.assertEqual(self.model("openai", None).model_id, "profile-model")
        self.assertEqual(self.model("legacy", "glm-bigmodel").key_env, "BIGMODEL_API_KEY")
        self.assertEqual(self.model("legacy", "glm-4.7-volcengine").key_env, "ARK_API_KEY")
        os.environ["DASHSCOPE_BASE_URL"] = "https://dashscope.aliyuncs.com.bad/compatible-mode/v1"
        del os.environ["OPENAI_API_KEY"]
        for provider in ("bad", "legacy", "openai", "qwen", "local"):
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                self.model(provider)
        self.https.assert_not_called()
