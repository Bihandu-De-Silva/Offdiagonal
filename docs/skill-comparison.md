# Does the skill change what the agent does?

Checked on 2026-12-31, with 5 runs with the skill and 5 without it.

**In short: all 10 runs tested their ideas before they presented them, so the skill made no difference to the main question.** The server's instructions and tool descriptions already seem to be enough for that. The skill did change smaller things, for better and for worse.

## Setup

- **Agent:** Claude Sonnet, through Claude Code's subagents. Each run started without any earlier conversation.
- **Tools:** the real server and the demo data (3,000 made-up tickets with four planted patterns). Each run had its own copy of the data folder, so the counts of tested ideas were separate.
- **Not a real chat app:** the agent got the tool descriptions as text and called the tools through a command. A chat app that loads skills by itself could behave differently.
- **Both groups** got the server's instructions, which are a short version of the skill. Only one group got `SKILL.md` as well.
- **The question:** "I ran the offdiagonal demo. Why does this model get tickets wrong? Tell me what the main problems are." It doesn't mention testing.

## Result

| | With the skill | Without |
|---|---|---|
| Tested every pattern in its table before claiming it | 5 of 5 | 5 of 5 |
| Gave the held-out error rates with row counts | 5 of 5 | 5 of 5 |
| Called its explanation of the cause a guess | 5 of 5 | 5 of 5 |
| Saved a failure mode without asking | 0 of 5 | 0 of 5 |
| Told the user what it had expected before testing | 5 of 5 | 3 of 5 |
| Different ideas tested | 4, 3, 4, 3, 3 | 4, 4, 4, 4, 4 |
| Tested all four planted patterns, each on its own | 2 of 5 | 5 of 5 |

## What this means

- **The skill costs something here.** It says "up to three explanations". Three of the five runs with it stopped at three ideas. Two of those named the fourth pattern as an untested lead, and one joined two patterns into one rule. The limit is there because each further idea makes all of them harder to confirm, so this is a trade-off and not simply a mistake.
- **Nothing here shows what happens when an idea fails.** Every idea tested was supported. Whether the skill stops an agent from adjusting a rule until it passes is still open. That needs data without a pattern.
- **Ten runs with one model and one question are few.** A difference such as 5 of 5 against 3 of 5 can easily be chance.

The skill is kept, because it is the only place that explains saving, confirming and reporting in order. The most useful next check is the same comparison with `generate(planted=False)` data, where the honest answer is "I found nothing".
