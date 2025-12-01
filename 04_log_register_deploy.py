# Databricks notebook source
# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the Agent as an MLflow Model
# MAGIC
# MAGIC Once the agent is passing your evaluation tests to your liking, you can Log it as a proper MLFlow Model.
# MAGIC

# COMMAND ----------

import mlflow
import os
mlflow.set_experiment(os.getcwd()+'/AdAgentDemo')

# COMMAND ----------

# MAGIC %md
# MAGIC After you run the below cell, check out the Agent Versions tab in the experiment. You will see that the model is logged with all the artifacts. 

# COMMAND ----------


from email_agent_with_mcp import LLM_ENDPOINT_NAME
from mlflow.models.resources import DatabricksFunction, DatabricksServingEndpoint
from pkg_resources import get_distribution

# Define resources for automatic auth passthrough
resources = [DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME)]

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
        python_model="email_agent_with_mcp.py",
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
# MAGIC
# MAGIC In this cell you are calling the model not using the agent file in this repo but by using the model we just logged to MLFLOW. 
# MAGIC
# MAGIC Check the experiment, notice how the traces still come through to the same place.
# MAGIC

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
# MAGIC
# MAGIC **Define the catalog.schema where you want the UC model to live**
# MAGIC
# MAGIC Now we will take it one step further and resgiter the MLFlow model as a Unity Catalog model. This allows us to govern the agent the same way we govern everything else in Databricks. It's one big unified platform.
# MAGIC
# MAGIC Then we will deploy the model as an endpoint which allows us to query the agent in many different ways. 

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

# Define UC model location. 
catalog = "" #ADD YOUR CATALOG NAME HERE
schema = "" #ADD YOUR SCHEMA NAME HERE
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
# MAGIC ## All Done
# MAGIC
# MAGIC Go look for you model in the Catalog and Schema you specified. Go  click into serving to see the endpoint that was created. 
# MAGIC