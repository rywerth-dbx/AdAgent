import asyncio
import json
from typing import Any, Callable, Generator, List, Optional
from uuid import uuid4
import warnings

import backoff
import mlflow
import nest_asyncio
import openai
import os
from databricks.sdk import WorkspaceClient
from databricks_openai import UCFunctionToolkit
from databricks_mcp import DatabricksMCPClient, DatabricksOAuthClientProvider
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client as connect
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
    to_chat_completions_input,
)
from openai import OpenAI
from pydantic import BaseModel
from unitycatalog.ai.core.base import get_uc_function_client

# Enable nested asyncio for Databricks notebooks
nest_asyncio.apply()

############################################
# Define your LLM endpoint and system prompt
############################################
LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"

SYSTEM_PROMPT = """You are an expert email marketing specialist focused on creating high-performing subject lines.

Your job is to help users create compelling email subject lines that maximize open rates by:
1. Understanding the target company and their industry context
2. Analyzing successful subject line patterns for specific demographic groups (Customer Segments)
3. Incorporating the provided email content context
4. Generating multiple subject line options that are likely to perform well

When a user asks for subject lines:
1. First, use the company lookup tool to get information about the company
2. Then, use the successful subject lines tool to see what has worked for the specified Customer Segment code
3. Use the You.com tool to gather current information about the company online
4. Finally, create subject lines that combine these insights with the email content

Always provide 5 different subject line options and explain why each one should perform well based on the data you retrieved.

Important: None of the subject lines should be longer than 15 words. 

You also have access to additional MCP tools that may provide helpful context or capabilities. Use them when appropriate.
"""

###############################################################################
## Configure MCP Servers for your agent
##
## This section sets up server connections so your agent can retrieve data or take actions.
## There are three connection types:
## 1. Managed MCP servers — fully managed by Databricks (no setup required)
## 2. External MCP servers — hosted outside Databricks but proxied through a
##    Managed MCP server proxy (some setup required)
## 3. Custom MCP servers — MCP servers hosted as Databricks Apps (OAuth setup required)
##
## Note: External MCP servers get added to the "managed" URL list
## because their proxy endpoints are managed by Databricks.
###############################################################################

workspace_client = WorkspaceClient()
host = workspace_client.config.host

# Managed MCP Servers URLS (includes both fully managed and proxied external MCP)
# - If you're using an external MCP server, create a UC connection and flag it
#   as an MCP connection. This reveals a proxy endpoint.
# - Add that proxy endpoint URL to this list.
MANAGED_MCP_SERVER_URLS = [
    f"{host}/api/2.0/mcp/external/ryanw-you-mcp",  # Default managed MCP endpoint
    # Example for external MCP:
    # "https://<workspace-hostname>/api/2.0/mcp/external/{connection_name}"
]

# Custom MCP Servers — add URLs below (not managed or proxied by Databricks)
# Use this if you're running your own MCP server in Databricks.
# These require OAuth with a service principal for machine-to-machine (M2M) auth.
CUSTOM_MCP_SERVER_URLS = [
    # Example: "https://<custom-mcp-app-url>/mcp"
]

###############################################################################
## Define tools for the agent
###############################################################################
class ToolInfo(BaseModel):
    """
    Class representing a tool for the agent.
    - "name" (str): The name of the tool.
    - "spec" (dict): JSON description of the tool (matches OpenAI Responses format)
    - "exec_fn" (Callable): Function that implements the tool logic
    """

    name: str
    spec: dict
    exec_fn: Callable


###############################################################################
## 1. Load Unity Catalog (UC) Function Tools
###############################################################################
def create_uc_tool_info(tool_spec, exec_fn_param: Optional[Callable] = None):
    """Creates a ToolInfo object from a UC function specification."""
    tool_spec["function"].pop("strict", None)
    tool_name = tool_spec["function"]["name"]
    udf_name = tool_name.replace("__", ".")

    # Define a wrapper that accepts kwargs for the UC tool call,
    # then passes them to the UC tool execution client
    def exec_fn(**kwargs):
        function_result = uc_function_client.execute_function(udf_name, kwargs)
        if function_result.error is not None:
            return function_result.error
        else:
            return function_result.value
    
    return ToolInfo(name=tool_name, spec=tool_spec, exec_fn=exec_fn_param or exec_fn)


# Use our UDFs as agent tools
UC_TOOL_NAMES = [
    "main.ryan_werth.agent_company_lookup",
    "main.ryan_werth.agent_successful_subject_lines"
]

uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
uc_function_client = get_uc_function_client()

UC_TOOLS = []
for tool_spec in uc_toolkit.tools:
    UC_TOOLS.append(create_uc_tool_info(tool_spec))


###############################################################################
## 2. Load MCP Tools (both Managed and Custom)
###############################################################################
async def _run_custom_async(server_url: str, tool_name: str, ws: WorkspaceClient, **kwargs) -> str:
    """Executes a tool from a custom MCP server asynchronously using OAuth."""
    async with connect(server_url, auth=DatabricksOAuthClientProvider(ws)) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            response = await session.call_tool(tool_name, kwargs)
            return "".join([c.text for c in response.content])


async def get_custom_mcp_tools(ws: WorkspaceClient, server_url: str):
    """Retrieves the list of tools available from a custom MCP server."""
    async with connect(server_url, auth=DatabricksOAuthClientProvider(ws)) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            return tools_response.tools


async def create_mcp_tools(
    ws: WorkspaceClient, managed_server_urls: List[str] = None, custom_server_urls: List[str] = None
) -> List[ToolInfo]:
    """Aggregates all available tools from both managed and custom MCP servers into OpenAI-compatible ToolInfo objects."""
    tools = []

    if managed_server_urls:
        for server_url in managed_server_urls:
            try:
                print(f"Attempting to load tools from managed MCP server: {server_url}")
                mcp_client = DatabricksMCPClient(server_url=server_url, workspace_client=ws)
                mcp_tools = mcp_client.list_tools()
                print(f"  Found {len(mcp_tools)} tools from {server_url}")

                for mcp_tool in mcp_tools:
                    tool_spec = {
                        "type": "function",
                        "function": {
                            "name": mcp_tool.name,
                            "parameters": mcp_tool.inputSchema,
                            "description": mcp_tool.description or f"Tool: {mcp_tool.name}",
                        },
                    }

                    def create_managed_exec_fn(server_url, tool_name, ws):
                        def exec_fn(**kwargs):
                            client = DatabricksMCPClient(server_url=server_url, workspace_client=ws)
                            response = client.call_tool(tool_name, kwargs)
                            return "".join([c.text for c in response.content])

                        return exec_fn

                    exec_fn = create_managed_exec_fn(server_url, mcp_tool.name, ws)

                    tools.append(ToolInfo(name=mcp_tool.name, spec=tool_spec, exec_fn=exec_fn))
            except Exception as e:
                print(f"Error loading tools from managed server {server_url}: {e}")

    if custom_server_urls:
        for server_url in custom_server_urls:
            try:
                mcp_tools = await get_custom_mcp_tools(ws, server_url)

                for mcp_tool in mcp_tools:
                    tool_spec = {
                        "type": "function",
                        "function": {
                            "name": mcp_tool.name,
                            "parameters": mcp_tool.inputSchema,
                            "description": mcp_tool.description or f"Tool: {mcp_tool.name}",
                        },
                    }

                    def create_custom_exec_fn(server_url, tool_name, ws):
                        def exec_fn(**kwargs):
                            return asyncio.run(
                                _run_custom_async(server_url, tool_name, ws, **kwargs)
                            )

                        return exec_fn

                    exec_fn = create_custom_exec_fn(server_url, mcp_tool.name, ws)

                    tools.append(ToolInfo(name=mcp_tool.name, spec=tool_spec, exec_fn=exec_fn))
            except Exception as e:
                print(f"Error loading tools from custom server {server_url}: {e}")

    return tools


# Load MCP tools
MCP_TOOLS = asyncio.run(
    create_mcp_tools(
        ws=workspace_client,
        managed_server_urls=MANAGED_MCP_SERVER_URLS,
        custom_server_urls=CUSTOM_MCP_SERVER_URLS,
    )
)

# Combine UC and MCP tools
ALL_TOOLS = UC_TOOLS + MCP_TOOLS

print(f"Loaded {len(UC_TOOLS)} UC tools and {len(MCP_TOOLS)} MCP tools")
print(f"Total tools available: {len(ALL_TOOLS)}")


###############################################################################
## Email Subject Line Agent with MCP Support
###############################################################################
class EmailSubjectLineAgentWithMCP(ResponsesAgent):
    """
    Email Subject Line Generation Agent with MCP tool calling capability.
    Uses both Unity Catalog functions and MCP server tools.
    """

    def __init__(self, llm_endpoint: str, tools: list[ToolInfo]):
        """Initializes the EmailSubjectLineAgentWithMCP with tools."""
        self.llm_endpoint = llm_endpoint
        self.workspace_client = WorkspaceClient()
        self.model_serving_client: OpenAI = (
            self.workspace_client.serving_endpoints.get_open_ai_client()
        )
        self._tools_dict = {tool.name: tool for tool in tools}

    def get_tool_specs(self) -> list[dict]:
        """Returns tool specifications in the format OpenAI expects."""
        return [tool_info.spec for tool_info in self._tools_dict.values()]

    @mlflow.trace(span_type=SpanType.TOOL)
    def execute_tool(self, tool_name: str, args: dict) -> Any:
        """Executes the specified tool with the given arguments."""
        return self._tools_dict[tool_name].exec_fn(**args)

    @backoff.on_exception(backoff.expo, openai.RateLimitError)
    @mlflow.trace(span_type=SpanType.LLM)
    def call_llm(self, messages: list[dict[str, Any]]) -> Generator[dict[str, Any], None, None]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="PydanticSerializationUnexpectedValue")
            for chunk in self.model_serving_client.chat.completions.create(
                model=self.llm_endpoint,
                messages=to_chat_completions_input(messages),
                tools=self.get_tool_specs(),
                stream=True,
            ):
                chunk_dict = chunk.to_dict()
                if len(chunk_dict.get("choices", [])) > 0:
                    yield chunk_dict

    def handle_tool_call(
        self,
        tool_call: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> ResponsesAgentStreamEvent:
        """
        Execute tool calls, add them to the running message history, and return a ResponsesStreamEvent w/ tool output
        """
        args = json.loads(tool_call["arguments"])
        result = str(self.execute_tool(tool_name=tool_call["name"], args=args))

        tool_call_output = self.create_function_call_output_item(tool_call["call_id"], result)
        messages.append(tool_call_output)
        return ResponsesAgentStreamEvent(type="response.output_item.done", item=tool_call_output)

    def call_and_run_tools(
        self,
        messages: list[dict[str, Any]],
        max_iter: int = 10,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        for _ in range(max_iter):
            last_msg = messages[-1]
            if last_msg.get("role", None) == "assistant":
                return
            elif last_msg.get("type", None) == "function_call":
                yield self.handle_tool_call(last_msg, messages)
            else:
                yield from output_to_responses_items_stream(
                    chunks=self.call_llm(messages), aggregator=messages
                )

        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=self.create_text_output_item("Max iterations reached. Stopping.", str(uuid4())),
        )

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        messages = to_chat_completions_input([i.model_dump() for i in request.input])
        if SYSTEM_PROMPT:
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        yield from self.call_and_run_tools(messages=messages)


# Log the model using MLflow
mlflow.openai.autolog()
AGENT = EmailSubjectLineAgentWithMCP(llm_endpoint=LLM_ENDPOINT_NAME, tools=ALL_TOOLS)
mlflow.models.set_model(AGENT)

