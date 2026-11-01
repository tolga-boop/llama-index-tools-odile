# llama-index-tools-odile

LlamaIndex tools for Odile Direct: find a participating business by phone number
and reach it through its available skills or a business call.

```sh
pip install llama-index-tools-odile
```

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.tools.odile import OdileDirectToolSpec

tools = OdileDirectToolSpec().to_tool_list()
agent = FunctionAgent(
    tools=tools,
    llm=your_configured_llm,
)
response = await agent.run(
    "Find the business at +15615550123"
)
print(response)
```

Lookups need no API key. Other tools may require an API key and permission;
pass `api_key` to `OdileDirectToolSpec` when needed.
See [developer documentation](https://odilelabs.com/developers) and
[pricing](https://odilelabs.com/pricing).
