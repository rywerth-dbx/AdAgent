# Databricks notebook source
# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Call the agent endpoint
# MAGIC

# COMMAND ----------

from databricks.sdk import WorkspaceClient


user_prompt = """
Write 3 subject lines for the email copy:
            
Nike is thrilled to announce the release of the all-new Air Zoom Nova, a next-generation running shoe engineered for peak performance and everyday style. Designed with advanced ZoomX cushioning technology and a breathable Flyknit upper, the Air Zoom Nova combines lightweight comfort with explosive energy return. This innovative design delivers unmatched speed, stability, and flexibility for athletes and streetwear enthusiasts alike. Available in select stores and online starting December 1, the Air Zoom Nova redefines what it means to run fast and live bold. 

for the company Nike and Customer Segment group 20 that generate the highest open rates
"""


input_msgs = [{"role": "user", "content": f"{user_prompt}"}]
endpoint = "<agent-endpoint-name>" # TODO: update this with your endpoint name
endpoint = "agents_main-ryan_werth-email_subject_line_agent" 

w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()

## Run for non-streaming responses. Invokes `predict`
response = client.responses.create(model=endpoint, input=input_msgs)
print(response)

# COMMAND ----------

## Include stream=True for streaming responses. Invokes `predict_stream`
streaming_response = client.responses.create(model=endpoint, input=input_msgs, stream=True)
for chunk in streaming_response:
  print(chunk)