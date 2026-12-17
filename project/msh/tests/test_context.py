"""Context-window policy tests (no GPU)."""

from msh.agent import ReactCodeAgent
from msh.context import NOTE, ContextBudget


class FakeTok:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return list(range(sum(len(m.get("content", "")) // 10 + 1 for m in messages)))


def test_fit_keeps_initial_and_recent_pairs():
    initial = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    body = []
    for i in range(5):
        body.append({"role": "assistant", "content": f"a{i}" * 10})
        body.append({"role": "user", "content": f"o{i}" * 10})
    msgs = initial + body
    fit = ContextBudget(prompt_budget=25, tokenizer=FakeTok()).fit(msgs, len(initial))
    assert fit.truncated
    assert fit.dropped_pairs > 0
    assert fit.messages[0] == initial[0]
    assert fit.messages[1]["content"].startswith("task")
    assert NOTE in "".join(m.get("content", "") for m in fit.messages)
    assert fit.messages[-2:] == body[-2:]
    assert fit.estimated_tokens <= fit.budget


def test_history_without_budget_is_unchanged():
    initial = [{"role": "user", "content": "task"}]

    class S:
        assistant = "a"
        output = "o"
    out = ReactCodeAgent.history(initial, [S(), S()])
    assert out[0] == initial[0]
    assert len(out) == 5


def test_history_with_budget_inserts_note():
    initial = [{"role": "user", "content": "task"}]

    class S:
        assistant = "a" * 100
        output = "o" * 100
    msgs, meta = ReactCodeAgent.history(initial, [S() for _ in range(8)], prompt_budget=60,
                                        tokenizer=FakeTok(), return_meta=True)
    assert meta["context_truncated"]
    assert NOTE in "".join(m.get("content", "") for m in msgs)


def test_count_handles_batch_encoding():
    class Tok:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            return {"input_ids": list(range(123)), "attention_mask": [1] * 123}
    cb = ContextBudget(prompt_budget=100, tokenizer=Tok())
    assert cb.count([{"role": "user", "content": "x" * 1000}]) == 123
