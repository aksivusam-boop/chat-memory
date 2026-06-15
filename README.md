# chat-memory

Pluggable **conversation memory** strategies for chat agents. A long
conversation eventually overflows the context window — these strategies decide
what to keep, all behind one tiny interface.

```python
add(role, content)   # append a turn
messages()           # the turns to send to the model
summary()            # optional running summary to fold into the system prompt
```

Keeping `summary()` separate from `messages()` matches the Messages API, where
the system prompt is distinct from the message list.

## Strategies

| Strategy | Keeps |
| --- | --- |
| `BufferMemory` | everything, verbatim |
| `WindowMemory(max_turns)` | the last *N* messages |
| `TokenWindowMemory(max_tokens)` | the most recent messages that fit a token budget |
| `SummaryMemory(keep_recent)` | recent turns verbatim + a running summary of the rest |

## Example

```python
from chat_memory import SummaryMemory

mem = SummaryMemory(keep_recent=6)
mem.add("user", "Let's plan a trip to Japan.")
mem.add("assistant", "Sounds great — when are you going?")
# ... many turns later ...

system_prompt = base_prompt
if mem.summary():
    system_prompt += "\n\nConversation so far:\n" + mem.summary()

response = call_claude(system=system_prompt, messages=[m.to_api() for m in mem.messages()])
```

## Production summaries

`SummaryMemory` takes any `Summarizer`. The default is an offline heuristic;
swap in a Claude-backed summarizer for high-quality recaps:

```python
class ClaudeSummarizer:
    def summarize(self, messages, prior) -> str:
        ...  # ask the model to update `prior` with the new messages

mem = SummaryMemory(keep_recent=8, summarizer=ClaudeSummarizer())
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
