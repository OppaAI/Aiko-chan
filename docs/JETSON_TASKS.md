# Working with Aiko on Jetson

After updating the checkout, reload Aiko at the next normal restart. The
local helpers use the existing Python environment. Conversation and
translation can keep using the configured Ministral model.

## Give Aiko a task

| Try in chat | What happens |
| --- | --- |
| `What is 17% of 239.50?` | Aiko uses decimal arithmetic and returns 40.715. |
| `Convert 50 km to miles` | She returns about 31.06856 miles. |
| `What date is 7 days before 2027-01-03?` | She counts calendar days and returns 2026-12-27. |
| `/time 2025-06-01 09:30 Vancouver to Tokyo` | She gives both dates, UTC offsets and zone names. |
| `/csv data/costs.csv` | She lists column names and a row count for a workspace file. |
| `/csv data/costs.csv cost by team` | She reports sum, mean, range and missing values, overall and by team. |
| `Translate "The meeting starts at nine." into French.` | The configured model translates the quoted source. |
| `/task Sum cost in data/costs.csv by team and save the result as a note titled "Costs"` | Aiko records the task, calculates, saves and compares the note with the result. |

For direct answers, Aiko recognizes complete requests. She applies the
inbound, tool and reply checks. A request with several independent actions
goes through the normal planner. The regular calculation, calendar, time
zone and CSV handlers need no generative model. Policy checks may use
local inference. Translation and summarization can also take pasted input
after a colon. Everything after that colon is source text. Use quotes for
the source when adding an explicit request to save a named note.

Use a relative path under the current user’s workspace. In chat, `/csv` paths
may only use letters, digits, `-` and `_` in each folder or file name, with a
single `.csv` ending — names with spaces or extra periods (such as
`my costs.v2.csv`) are not recognized; rename the file first. CSV analysis
accepts UTF-8, a header row with unique names, at most 32 columns, 50,000
records, 2 MiB, 64 KiB per record and 16 distinct groups. Blank numeric
cells are counted separately. Malformed rows, mixed numeric and text
values or exceeded limits stop the calculation. Group labels and column
names appear in the reply, so choose them with care.

Use IANA zone names for locations outside the short city list. A repeated
or missing wall time requires clarification. `today` follows Aiko’s configured
time zone. Calculator inputs are limited to 160 characters, basic arithmetic,
parentheses and percentages. Decimal results have up to 32 significant digits.

## Teach a conversation preference

- “When I vent, just listen.”
- “When I ask for feedback, challenge my assumptions.”
- “When I ask for feedback, be gentle.”
- “Forget my feedback preferences.”

A specific request on the current turn can override a usual response style.
`/reflect learning` explains which preferences came from a direct request and
which emerged from repeated feedback. Aiko keeps a bounded count per known
preference in each user’s cognitive state. With persistence enabled, a
single timer batches changes over two seconds. A sudden power loss can lose
a pending batch. Forgetting a response preference clears that setting and
its supporting count. It does not erase chat history or other personal notes.

`/reflect skills` reports recent successes, setbacks and recovery from the
last six tool results. `/reflect mood` describes a simulated conversational
state. `/reflect awareness` explains its limits. These reports do not
measure intelligence or establish subjective experience.

## Pause, review and recover

Use `/tasks` to find a task and `/tasks <id>` to inspect it. Answer a
clarification with `/resume <id> <answer>`. Aiko checks the stored request
again before resuming. To authorize or decline one paused action, review the
original request and use the full code in `approve run-…`, `deny run-…`,
`approve ccc-…` or `deny ccc-…`. A decline leaves the task paused. Resuming
does not carry the previous authorization forward.

If Aiko loses confirmation of a write, check the destination before using
`/resolve-task <id> completed` or `/resolve-task <id> not-run`. A resumed
local note task checks a recorded saved path without writing a second copy.
An approval alone does not complete the rest of a task. Use `/resume <id>`
when ready.

See [Playground self-coding](SELF_CODING.md) for limits on code changes and
sandbox execution.
