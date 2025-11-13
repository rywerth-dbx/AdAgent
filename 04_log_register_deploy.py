# Databricks notebook source
# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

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
catalog = "main"
schema = "ryan_werth"
model_name = "email_subject_line_agent"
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