# Databricks notebook source
# MAGIC %md
# MAGIC # Evaluation in Production
# MAGIC
# MAGIC So in notebook 3 we saw how you can evaluate your agent with mlflow.genai.evaluate()
# MAGIC
# MAGIC But what about once it is in prod? Can we keep judging it? That is where scorers come into play. There is a section for production scorers in the experiment UI, but we are going to add one with code
# MAGIC

# COMMAND ----------

import mlflow
import os
mlflow.set_experiment(os.getcwd()+'/AdAgentDemo')

# COMMAND ----------

# MAGIC %md
# MAGIC Just like before we will use Out of the Box scorers from mlflow.genai.scorers. But this time we will register it with a name. Since we have the experiment set above, it will register the scorer to that experiment. 
# MAGIC
# MAGIC And then we start the judge and feed it a sample rate. This will define how many of the traces that come in it will score. For the purpose of this exercise let's set it at 1. 

# COMMAND ----------

from mlflow.genai.scorers import Safety, ScorerSamplingConfig

# Register the scorer with a name and start monitoring
safety_judge = Safety().register(name="my_safety_judge")  # name must be unique to experiment
safety_judge = safety_judge.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))

# COMMAND ----------

# MAGIC %md
# MAGIC Check the experiment UI and go to the scorers tab. You should see this new scorer. Now return to notebook 5 and send another query at the endpoint. You should see this new query is scored.