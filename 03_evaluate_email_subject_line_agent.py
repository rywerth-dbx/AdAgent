# Databricks notebook source
# MAGIC %md
# MAGIC ## Evaluate the Agent
# MAGIC
# MAGIC Now that we know the agent works (responds to you) it's time to learn how to [evaluate responses](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/) in bulk. 

# COMMAND ----------

# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import os
mlflow.set_experiment(os.getcwd()+'/AdAgentDemo')

# COMMAND ----------

# MAGIC %md
# MAGIC ## OOTB Scorers
# MAGIC
# MAGIC First we will run with some out of the box "scorers" for safety and relevance. 
# MAGIC
# MAGIC After you run this cell check the evaluation runs tab in the experiment. You should see the traces being scored.
# MAGIC
# MAGIC Find all of the scorers Databricks has to offer [here](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/predefined-judge-scorers#available-judges)
# MAGIC
# MAGIC

# COMMAND ----------

from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines
from email_agent_with_mcp import AGENT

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

# Run the evaluation through mlflow.genai.evaluate
# When you are done check the "Evaluation Runs" Tab in the experiment 
eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=lambda input: AGENT.predict({"input": input}),
    scorers=[RelevanceToQuery() 
             ,Safety()
             ],
)

print("Evaluation completed - check MLflow UI for results")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Custom Scorer
# MAGIC
# MAGIC Now we can get a bit more customized by using the more general "Guidelines" scorer. In this case we will instruct the scorer to flag when the subject lines are longer than 10 words. 
# MAGIC
# MAGIC Since nothing in our system prompt told the agent to keep subject lines under 10 words this should fail. 
# MAGIC
# MAGIC It's important to grow from failure. Add something to the system prompt in the agent code to see if we can get this to pass. 

# COMMAND ----------

from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines
from email_agent_with_mcp import AGENT

length_guideline = Guidelines(
    guidelines="The subject lines should be no longer than 10 words. The reasoning provided can be longer.",
    violation_score=100,
    violation_message="The response is too long.",
    name="length_guideline"
)

eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=lambda input: AGENT.predict({"input": input}),
    scorers=[RelevanceToQuery() 
             ,Safety()
             ,length_guideline # added the new guideline
             ],
)



# COMMAND ----------

# MAGIC %md
# MAGIC # Tip of the Iceberg
# MAGIC
# MAGIC This is the start of what you can do for evaluating agents, but there is much more.
# MAGIC
# MAGIC [Custom Judges](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/custom-judge/create-custom-judge)
# MAGIC
# MAGIC [Building Evaluation Datasets](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/build-eval-dataset)
# MAGIC
# MAGIC