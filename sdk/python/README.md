# RolloutDB Python SDK

Zero-dependency (stdlib-only) Python client and `Session` recorder for [RolloutDB](https://github.com/soumyacodes007/rolloutdb).

## Install

```bash
pip install ./sdk/python
```

## Quickstart

```python
from rolloutdb import RolloutDB

db = RolloutDB("http://127.0.0.1:8787", redact_mode="redact")
with db.session(project="swe", dataset="bench", task_id="issue-1", model="qwen3-32b") as s:
    s.llm_step(
        input_messages=[{"role": "user", "content": "Fix failing test"}],
        output_text="Running pytest...",
        input_tokens=200,
        output_tokens=20,
    )
    s.tool_step("pytest", output_text="10 passed")
    s.set_reward(1.0)
```
