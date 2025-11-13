# Databricks notebook source
# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluate the Agent

# COMMAND ----------

import mlflow
import os

# COMMAND ----------

from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines
from email_agent import AGENT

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

length_guideline = Guidelines(
    guidelines="The subject lines should be no longer than 10 words. The reasoning provided can be longer.",
    violation_score=100,
    violation_message="The response is too long."
)

# Run evaluation
eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=lambda input: AGENT.predict({"input": input}),
    scorers=[RelevanceToQuery() 
             ,Safety() 
             #,length_guideline
             ],
)

print("Evaluation completed - check MLflow UI for results")