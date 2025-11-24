# Databricks notebook source
# MAGIC %md
# MAGIC ## Test the Email Subject Line Agent
# MAGIC
# MAGIC Let's test the agent with the Nike example to make sure it works correctly.
# MAGIC
# MAGIC After you get a response go checkout the experiment to look at the traces. 

# COMMAND ----------

# MAGIC %pip install -U -qqqq backoff databricks-openai uv databricks-agents databricks_mcp mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import os
mlflow.set_experiment(os.getcwd()+'/AdAgentDemo')

# COMMAND ----------

#from email_agent import AGENT
from email_agent_with_mcp import AGENT

# Test with the Nike example
test_request = {
    "input": [
        {
            "role": "user", 
            "content": """
            Write 3 subject lines for the email copy:
            
            Nike is thrilled to announce the release of the all-new Air Zoom Nova, a next-generation running shoe engineered for peak performance and everyday style. Designed with advanced ZoomX cushioning technology and a breathable Flyknit upper, the Air Zoom Nova combines lightweight comfort with explosive energy return. This innovative design delivers unmatched speed, stability, and flexibility for athletes and streetwear enthusiasts alike. Available in select stores and online starting December 1, the Air Zoom Nova redefines what it means to run fast and live bold. 

            for the company Nike and Customer Segment group 20 that generate the highest open rates
            """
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
# MAGIC # Go Checkout the Experiment to See the Trace!
# MAGIC