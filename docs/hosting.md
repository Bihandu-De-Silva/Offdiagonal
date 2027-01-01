# Hosting the public demo

`offdiagonal serve-demo` lets people try Offdiagonal without installing it. They add one address to their chat app. It has only the made-up tickets, and can't load files. **It isn't running anywhere yet.**

## Try it on your computer

```
uv run offdiagonal demo
uv run offdiagonal serve-demo
```

Then connect [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) to `http://localhost:8000/mcp` with the transport "Streamable HTTP". Claude can't reach it there, because its connectors call from Anthropic's servers.

## What a visitor gets

- A private copy of the demo, which is deleted two hours after it was started, or when the server restarts. Then the agent is told to start a new one.
- The same map, lasso, tests and report as in the real program.
- A key instead of an account: the random ID of their demo. [SECURITY.md](../SECURITY.md#the-public-demo) says what that means.

## What limits the cost

The program can't know what a server costs, so the real limit has to be set where it is hosted. These limits only make sure that **one small server is always enough**:

| Limit | Value |
|---|---|
| Demos at the same time | 300, each at most about 1 MB on disk |
| New demos | 10 a minute, for everyone together |
| Calls | 120 a minute for one demo, and 1,200 requests a minute in all |
| Saved selections, tests and failure modes | 200 for one demo |
| Tools that run at the same time | 8 |
| Size of a request | 64 KB |

They are in `DemoLimits` in `src/offdiagonal/server/hosted.py`.

**There is no limit per address on purpose.** Everyone who uses Claude arrives from the same few addresses, so such a limit would treat them all as one person.

**Never run more than one copy.** The demos are on the disk of one server, and the counters are in its memory. With two, visitors would lose their demo at random. One copy is also what keeps the cost fixed.

## Put it online

`deploy/Dockerfile` builds everything, also the demo, so the server needs no setup and no disk that stays. It listens on `PORT`. Set `DEMO_HOSTNAME` to the public name without `https://`, or every request is refused. On Render that isn't needed.

What we know about the choices, read on 31 December 2026. Check it again before you decide, because these change often.

| | Cost | What stops the spending |
|---|---|---|
| [Render](https://render.com/docs/free), free | $0 | Without a payment method on the account, it suspends the service instead of charging |
| [Render](https://render.com/docs/compute-plans), smallest paid | $7 a month | Fixed price for the server. Traffic above what is included can cost more |
| [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview) | The server is free, but this kind needs a PRO account | Free hardware has no hourly price |
| Google Cloud Run | Can stay free | **Nothing by default.** A budget only sends an email |

**The free one at Render is the best start.** It has 0.1 of a processor and 512 MB of memory. With the processor slowed down to about that, the server started in 10 seconds here, most answers took about a second or less, and the first test of an idea took 8. The most memory it used was about 360 MB, with nine visitors at once at full speed. It sleeps after 15 minutes without visitors, and Render says that waking up takes about a minute. The first attempt to connect may fail because of that.

Steps at Render:

1. Make an account **without adding a payment method**.
2. Choose **New > Web Service** and this repository, with Docker as the language.
3. Set **Dockerfile Path** to `deploy/Dockerfile`, the instance type to **Free**, and the health check path to `/health`.
4. When it runs, open its address in a browser. A short text explains what to do next.
5. In Claude, add `https://<name>.onrender.com/mcp` as a custom connector, without a sign-in. Ask: "Start the demo and open its error map."

## Check it before you share the address

1. The map opens, and a lasso reaches the agent.
2. Start the demo in a second chat. It shows nothing from the first one.
3. Ask the agent to load a file. It should say that this demo can't.
4. Look at the bill page of the host after a week.

If Claude can't connect, look at the log for "Invalid Host header" or "Invalid Origin header". The first means that `DEMO_HOSTNAME` is wrong. The second names an address to add in `create_app` in `hosted.py`: only those of Claude are in there, and other chat apps weren't tried.

To take it offline, suspend or delete the service there. Nothing of the visitors remains.
