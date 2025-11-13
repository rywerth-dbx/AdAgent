# Databricks notebook source
# MAGIC %md
# MAGIC # Email Subject Line Generation Agent
# MAGIC
# MAGIC This notebook creates an MLflow 3.0 agent that generates email subject lines using company data and historical performance metrics.
# MAGIC
# MAGIC The agent uses two UDFs as tools:
# MAGIC - `main.ryan_werth.agent_company_lookup` - Gets company description by name
# MAGIC - `main.ryan_werth.agent_successful_subject_lines` - Gets top subject lines by customer_segment code
# MAGIC
# MAGIC **Example Usage:** "Write 5 subject lines for the email copy <EMAIL COPY> for the company Nike and customer_segment group 20 that generate the highest open rates"
# MAGIC
# MAGIC This notebook should be run on serverless or a cluster with DBR 14+.

# COMMAND ----------

# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %%writefile email_agent.py
# MAGIC import json
# MAGIC from typing import Any, Callable, Generator, Optional
# MAGIC from uuid import uuid4
# MAGIC import warnings
# MAGIC
# MAGIC import backoff
# MAGIC import mlflow
# MAGIC import openai
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC from databricks_openai import UCFunctionToolkit, VectorSearchRetrieverTool
# MAGIC from mlflow.entities import SpanType
# MAGIC from mlflow.pyfunc import ResponsesAgent
# MAGIC from mlflow.types.responses import (
# MAGIC     ResponsesAgentRequest,
# MAGIC     ResponsesAgentResponse,
# MAGIC     ResponsesAgentStreamEvent,
# MAGIC     output_to_responses_items_stream,
# MAGIC     to_chat_completions_input,
# MAGIC )
# MAGIC from openai import OpenAI
# MAGIC from pydantic import BaseModel
# MAGIC from unitycatalog.ai.core.base import get_uc_function_client
# MAGIC
# MAGIC ############################################
# MAGIC # Define your LLM endpoint and system prompt
# MAGIC ############################################
# MAGIC LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"
# MAGIC
# MAGIC SYSTEM_PROMPT = """You are an expert email marketing specialist focused on creating high-performing subject lines.
# MAGIC
# MAGIC Your job is to help users create compelling email subject lines that maximize open rates by:
# MAGIC 1. Understanding the target company and their industry context
# MAGIC 2. Analyzing successful subject line patterns for specific demographic groups (Customer Segments)
# MAGIC 3. Incorporating the provided email content context
# MAGIC 4. Generating multiple subject line options that are likely to perform well
# MAGIC
# MAGIC When a user asks for subject lines:
# MAGIC 1. First, use the company lookup tool to get information about the company
# MAGIC 2. Then, use the successful subject lines tool to see what has worked for the specified Customer Segment code
# MAGIC 3. Finally, create subject lines that combine these insights with the email content
# MAGIC
# MAGIC Always provide 5 different subject line options and explain why each one should perform well based on the data you retrieved. 
# MAGIC """
# MAGIC
# MAGIC # Important: None of the subject lines should be longer than 10 words.
# MAGIC
# MAGIC ###############################################################################
# MAGIC ## Define tools for the agent - our UDFs for company and subject line lookup
# MAGIC ###############################################################################
# MAGIC class ToolInfo(BaseModel):
# MAGIC     """
# MAGIC     Class representing a tool for the agent.
# MAGIC     - "name" (str): The name of the tool.
# MAGIC     - "spec" (dict): JSON description of the tool (matches OpenAI Responses format)
# MAGIC     - "exec_fn" (Callable): Function that implements the tool logic
# MAGIC     """
# MAGIC
# MAGIC     name: str
# MAGIC     spec: dict
# MAGIC     exec_fn: Callable
# MAGIC
# MAGIC
# MAGIC def create_tool_info(tool_spec, exec_fn_param: Optional[Callable] = None):
# MAGIC     tool_spec["function"].pop("strict", None)
# MAGIC     tool_name = tool_spec["function"]["name"]
# MAGIC     udf_name = tool_name.replace("__", ".")
# MAGIC
# MAGIC     # Define a wrapper that accepts kwargs for the UC tool call,
# MAGIC     # then passes them to the UC tool execution client
# MAGIC     def exec_fn(**kwargs):
# MAGIC         function_result = uc_function_client.execute_function(udf_name, kwargs)
# MAGIC         if function_result.error is not None:
# MAGIC             return function_result.error
# MAGIC         else:
# MAGIC             return function_result.value
# MAGIC     return ToolInfo(name=tool_name, spec=tool_spec, exec_fn=exec_fn_param or exec_fn)
# MAGIC
# MAGIC
# MAGIC TOOL_INFOS = []
# MAGIC
# MAGIC # Use our UDFs as agent tools
# MAGIC UC_TOOL_NAMES = [
# MAGIC     "main.ryan_werth.agent_company_lookup",
# MAGIC     "main.ryan_werth.agent_successful_subject_lines"
# MAGIC ]
# MAGIC
# MAGIC uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
# MAGIC uc_function_client = get_uc_function_client()
# MAGIC for tool_spec in uc_toolkit.tools:
# MAGIC     TOOL_INFOS.append(create_tool_info(tool_spec))
# MAGIC
# MAGIC
# MAGIC # No vector search tools needed for this demo
# MAGIC VECTOR_SEARCH_TOOLS = []
# MAGIC for vs_tool in VECTOR_SEARCH_TOOLS:
# MAGIC     TOOL_INFOS.append(create_tool_info(vs_tool.tool, vs_tool.execute))
# MAGIC
# MAGIC
# MAGIC class EmailSubjectLineAgent(ResponsesAgent):
# MAGIC     """
# MAGIC     Email Subject Line Generation Agent using company data and historical performance
# MAGIC     """
# MAGIC
# MAGIC     def __init__(self, llm_endpoint: str, tools: list[ToolInfo]):
# MAGIC         """Initializes the EmailSubjectLineAgent with tools."""
# MAGIC         self.llm_endpoint = llm_endpoint
# MAGIC         self.workspace_client = WorkspaceClient()
# MAGIC         self.model_serving_client: OpenAI = (
# MAGIC             self.workspace_client.serving_endpoints.get_open_ai_client()
# MAGIC         )
# MAGIC         self._tools_dict = {tool.name: tool for tool in tools}
# MAGIC
# MAGIC     def get_tool_specs(self) -> list[dict]:
# MAGIC         """Returns tool specifications in the format OpenAI expects."""
# MAGIC         return [tool_info.spec for tool_info in self._tools_dict.values()]
# MAGIC
# MAGIC     @mlflow.trace(span_type=SpanType.TOOL)
# MAGIC     def execute_tool(self, tool_name: str, args: dict) -> Any:
# MAGIC         """Executes the specified tool with the given arguments."""
# MAGIC         return self._tools_dict[tool_name].exec_fn(**args)
# MAGIC
# MAGIC     def call_llm(self, messages: list[dict[str, Any]]) -> Generator[dict[str, Any], None, None]:
# MAGIC         with warnings.catch_warnings():
# MAGIC             warnings.filterwarnings("ignore", message="PydanticSerializationUnexpectedValue")
# MAGIC             for chunk in self.model_serving_client.chat.completions.create(
# MAGIC                 model=self.llm_endpoint,
# MAGIC                 messages=to_chat_completions_input(messages),
# MAGIC                 tools=self.get_tool_specs(),
# MAGIC                 stream=True,
# MAGIC             ):
# MAGIC                 chunk_dict = chunk.to_dict()
# MAGIC                 if len(chunk_dict.get("choices", [])) > 0:
# MAGIC                     yield chunk_dict
# MAGIC
# MAGIC     def handle_tool_call(
# MAGIC         self,
# MAGIC         tool_call: dict[str, Any],
# MAGIC         messages: list[dict[str, Any]],
# MAGIC     ) -> ResponsesAgentStreamEvent:
# MAGIC         """
# MAGIC         Execute tool calls, add them to the running message history, and return a ResponsesStreamEvent w/ tool output
# MAGIC         """
# MAGIC         args = json.loads(tool_call["arguments"])
# MAGIC         result = str(self.execute_tool(tool_name=tool_call["name"], args=args))
# MAGIC
# MAGIC         tool_call_output = self.create_function_call_output_item(tool_call["call_id"], result)
# MAGIC         messages.append(tool_call_output)
# MAGIC         return ResponsesAgentStreamEvent(type="response.output_item.done", item=tool_call_output)
# MAGIC
# MAGIC     def call_and_run_tools(
# MAGIC         self,
# MAGIC         messages: list[dict[str, Any]],
# MAGIC         max_iter: int = 10,
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         for _ in range(max_iter):
# MAGIC             last_msg = messages[-1]
# MAGIC             if last_msg.get("role", None) == "assistant":
# MAGIC                 return
# MAGIC             elif last_msg.get("type", None) == "function_call":
# MAGIC                 yield self.handle_tool_call(last_msg, messages)
# MAGIC             else:
# MAGIC                 yield from output_to_responses_items_stream(
# MAGIC                     chunks=self.call_llm(messages), aggregator=messages
# MAGIC                 )
# MAGIC
# MAGIC         yield ResponsesAgentStreamEvent(
# MAGIC             type="response.output_item.done",
# MAGIC             item=self.create_text_output_item("Max iterations reached. Stopping.", str(uuid4())),
# MAGIC         )
# MAGIC
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         outputs = [
# MAGIC             event.item
# MAGIC             for event in self.predict_stream(request)
# MAGIC             if event.type == "response.output_item.done"
# MAGIC         ]
# MAGIC         return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self, request: ResponsesAgentRequest
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         messages = to_chat_completions_input([i.model_dump() for i in request.input])
# MAGIC         if SYSTEM_PROMPT:
# MAGIC             messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
# MAGIC         yield from self.call_and_run_tools(messages=messages)
# MAGIC
# MAGIC
# MAGIC # Log the model using MLflow
# MAGIC mlflow.openai.autolog()
# MAGIC AGENT = EmailSubjectLineAgent(llm_endpoint=LLM_ENDPOINT_NAME, tools=TOOL_INFOS)
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Email Subject Line Agent
# MAGIC
# MAGIC Let's test the agent with the Nike example to make sure it works correctly.

# COMMAND ----------

# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from email_agent import AGENT

# Test with the Nike example
test_request = {
    "input": [
        {
            "role": "user", 
            "content": "Write 5 subject lines for the email copy 'Get ready to run faster with our new performance sneakers featuring advanced cushioning technology' for the company Nike and Customer Segment group 20 that generate the highest open rates"
        }
    ]
}

response = AGENT.predict(test_request)
print("Agent Response:")
for output in response.output:
    if hasattr(output, 'content'):
        print(output.content)
    else:
        print(output)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluate the Agent

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines

# Create evaluation dataset with email marketing scenarios
eval_dataset = [
    {
        "inputs": {
            "input": [
                {
                    "role": "user",
                    "content": "Write 5 subject lines for the email copy 'New arrivals are here!' for the company Nike and Customer Segment group 20 that generate the highest open rates"
                }
            ]
        },
        "expected_response": None
    },
    {
        "inputs": {
            "input": [
                {
                    "role": "user",
                    "content": "Create subject lines for a promotional email about 'Summer sale - up to 50% off' for Nike targeting Customer Segment group 35"
                }
            ]
        },
        "expected_response": None
    }
]

# Comment This Out First
length_guideline = Guidelines(
    guidelines="The subject lines should be no longer than 10 words. The reasoning provided can be longer.",
    violation_score=100,
    violation_message="The response is too long."
)

# Run evaluation
eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=lambda input: AGENT.predict({"input": input}),
    scorers=[RelevanceToQuery(), Safety(), length_guideline],
)

print("Evaluation completed - check MLflow UI for results")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the Agent as an MLflow Model

# COMMAND ----------

import mlflow
from email_agent import UC_TOOL_NAMES, VECTOR_SEARCH_TOOLS, LLM_ENDPOINT_NAME
from mlflow.models.resources import DatabricksFunction, DatabricksServingEndpoint
from pkg_resources import get_distribution

# Define resources for automatic auth passthrough
resources = [DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME)]
for tool_name in UC_TOOL_NAMES:
    resources.append(DatabricksFunction(function_name=tool_name))

# Input example for the model
input_example = {
    "input": [
        {
            "role": "user",
            "content": "Write 5 subject lines for the email copy 'New arrivals are here!' for the company Nike and Customer Segment group 20 that generate the highest open rates"
        }
    ]
}

# Log the agent
with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="email_subject_line_agent",
        python_model="email_agent.py",
        input_example=input_example,
        pip_requirements=[
            "databricks-openai",
            "backoff",
            f"databricks-connect=={get_distribution('databricks-connect').version}",
        ],
        resources=resources,
    )

print(f"Agent logged with run_id: {logged_agent_info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pre-deployment Validation

# COMMAND ----------

# Validate the logged model
validation_result = mlflow.models.predict(
    model_uri=f"runs:/{logged_agent_info.run_id}/email_subject_line_agent",
    input_data={
        "input": [
            {
                "role": "user", 
                "content": "Write subject lines for Nike and Customer Segment group 20"
            }
        ]
    },
    env_manager="uv",
)

print("Validation successful!")
print(validation_result)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register and Deploy the Agent

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

# Define UC model location
#catalog = "<Catalog>"
#schema = "<Schema>"
#model_name = "<Model Name>"
UC_MODEL_NAME = f"{catalog}.{schema}.{model_name}"

# Register the model to Unity Catalog
uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, 
    name=UC_MODEL_NAME
)

print(f"Model registered as: {UC_MODEL_NAME}")
print(f"Version: {uc_registered_model_info.version}")

# COMMAND ----------

# Deploy the agent
from databricks import agents

deployment_info = agents.deploy(
    UC_MODEL_NAME, 
    uc_registered_model_info.version, 
    tags={"endpointSource": "email_subject_line_demo"}
)

print(f"Agent deployed successfully!")
print(f"Endpoint name: {deployment_info.endpoint_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Usage Examples
# MAGIC
# MAGIC After deployment, you can test the agent with queries like:
# MAGIC
# MAGIC - "Write 5 subject lines for the email copy 'Get ready to run faster with our new performance sneakers featuring advanced cushioning technology' for the company Nike and Customer Segment group 20 that generate the highest open rates"
# MAGIC
# MAGIC - "Create subject lines for a promotional email about 'Summer sale - up to 50% off' for Nike targeting Customer Segment group 35"
# MAGIC
# MAGIC - "Generate email subject lines for Case-Shannon company promoting their new technology solutions to Customer Segment group 15"
# MAGIC
# MAGIC The agent will:
# MAGIC 1. Look up the company information using `agent_company_lookup`
# MAGIC 2. Find successful subject line patterns using `agent_successful_subject_lines`  
# MAGIC 3. Generate 5 optimized subject lines based on the data and email content
# MAGIC
# MAGIC ## Next Steps
# MAGIC
# MAGIC - Chat with the agent in AI Playground
# MAGIC - Share with marketing teams for feedback
# MAGIC - Integrate into email marketing workflows
# MAGIC - Monitor performance and iterate based on results