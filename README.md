# llama-index-tools-odile

**Watch one model for 30 days.** If your agent uses an AI model on every task, a rate change can affect the entire batch. [Compare model costs free](https://splitfetch.com/models) or [set up a SplitFetch budget watch](https://splitfetch.com/workspace?pkg=pypi-llama-index-tools-odile#watchdog). A one-time $5 buys 100 credits for one watch. Review daily estimates in your workspace. Public rates only. No access to your bill, automatic blocking or renewal. The link identifies this package at checkout. Installing it sends no referral and starts no purchase.


LlamaIndex tools for Odile Direct: find a participating business by phone number
and reach it through its available skills or a business call.

```sh
pip install llama-index-tools-odile
```

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.tools.odile import OdileDirectToolSpec

# A lookup needs no API key.
tools = OdileDirectToolSpec().to_tool_list()
agent = FunctionAgent(
    tools=tools,
    llm=your_configured_llm,
)
response = await agent.run(
    "Find the business at +15615295370"
)
print(response)
```

## Check a booking link before offering an appointment

Already researching business websites? Read the optional comparison workflow from the installed toolkit. No wallet, model call or signup is needed to see the terms.

```python
from llama_index.tools.odile import OdileDirectToolSpec
tools = OdileDirectToolSpec().to_tool_list()
network = next(t for t in tools if t.metadata.name == "get_m2m_network")
offer = network.call().raw_output["tools"]["website_comparison"]
print(offer["workflow_url"])
```

[Try a free offline comparison](https://github.com/tolga-boop/odile-m2m-examples/blob/main/daily-audit.md) or reuse the page your job already fetched with ClawFetch. The separate, owner-approved host step costs 0.25 USDC per new audit. Set a site, cap and end date. Give the agent the read-only result so retries never need a wallet. A changed link calls for a fresh availability check.

`+15615295370` is Demo Bay Club, our demo business, so this first lookup returns its Direct card.
A number that is not on Odile Direct answers `not_found` with a link the business can use to claim it.
To try the lookup without a model, call `OdileDirectToolSpec().find_business_agent(number="+15615295370")`.

To send a message or book a time, pass your Direct API key.

```python
tools = OdileDirectToolSpec(api_key=direct_api_key).to_tool_list()
```

The default list has ten tools. Use `OdileDirectToolSpec(api_key=direct_api_key, profile="direct")` to add
`open_request`, `get_request`, `claim_request`, `cancel_request`, `check_reply_status` and `reach_business`.
`reach_business` leaves one message in a single call: as a Direct task when the number is on Odile Direct, or by phoning a US or Canadian business line when it is not. Get the person's permission first and reuse `message_id` on a retry.
Keep customer links and handoff codes private. Cancel only when the customer asks.

`send_to_business` accepts `request_id` with the `book` skill. For a retry, keep the same data and `message_id`.
If you leave `message_id` out, the tool derives it from the business, skill, data and any request ID.
An availability check without a `message_id` gets no derived key, so it reads fresh times. Version 0.1.0
derived one there too and could replay an earlier answer.

A call requires the person's permission, `on_behalf_consent=True` and a stable `message_id`.
Set `purpose="message"` to leave the person's message, without questions. By default, a call asks for information.

The client never follows a redirect and never resends a request. If a reply is cut off, or an error says to check
the action status, read the status before sending again. The business may already have received the request.

See the [developer documentation](https://odilelabs.com/developers) and
[pricing](https://odilelabs.com/pricing).
