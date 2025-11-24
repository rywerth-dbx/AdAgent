# Databricks notebook source
# MAGIC %md
# MAGIC # Email Subject Line Agent - UDF Creation
# MAGIC
# MAGIC This notebook creates User Defined Functions (UDFs) that will be used as tools by our MLFlow 3.0 agent.
# MAGIC
# MAGIC ## UDFs Created:
# MAGIC 1. `get_company_description` - Retrieves company description by name
# MAGIC 2. `get_successful_subject_lines` - Retrieves high-performing subject lines by customer_segment code

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Simple SQL UDFs in Unity Catalog
# MAGIC
# MAGIC Create simplified SQL-based UDFs for better performance and maintainability.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION <catalog>.<schema>.agent_company_lookup(company_name_lookup STRING)
# MAGIC RETURNS STRING
# MAGIC LANGUAGE SQL
# MAGIC COMMENT 'Gets company description by name'
# MAGIC RETURN (
# MAGIC   SELECT company_description 
# MAGIC   FROM <catalog>.<schema>.company_info 
# MAGIC   WHERE LOWER(company_name) LIKE LOWER(CONCAT('%', company_name_lookup, '%'))
# MAGIC   LIMIT 1
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION <catalog>.<schema>.agent_successful_subject_lines(customer_segment_lookup INT)
# MAGIC RETURNS STRING
# MAGIC LANGUAGE SQL
# MAGIC COMMENT 'Gets top subject lines by customer_segment code'
# MAGIC RETURN (
# MAGIC   SELECT STRING_AGG(subject_line, '; ')
# MAGIC   FROM (
# MAGIC     SELECT subject_line
# MAGIC     FROM <catalog>.<schema>.historical_performance 
# MAGIC     WHERE customer_segment = customer_segment_lookup
# MAGIC     ORDER BY open_rate DESC
# MAGIC     LIMIT 5
# MAGIC   )
# MAGIC )
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Simple SQL UDFs

# COMMAND ----------

# Test the simple UDFs
print("Testing Company Lookup UDF:")
result = spark.sql("SELECT <catalog>.<schema>.agent_company_lookup('Nike') as result").collect()[0]["result"]
print(result)

print("\nTesting Successful Subject Lines UDF:")
result = spark.sql("SELECT <catalog>.<schema>.agent_successful_subject_lines(20) as result").collect()[0]["result"]
print(result)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC Successfully created two simple SQL UDFs for demo purposes:
# MAGIC
# MAGIC 1. **`agent_company_lookup(company_name)`**
# MAGIC    - Returns company description for a given company name
# MAGIC    - Simple fuzzy matching with LIKE
# MAGIC
# MAGIC 2. **`agent_successful_subject_lines(prizm_code)`**
# MAGIC    - Returns top 5 subject lines for a PRIZM code
# MAGIC    - Ordered by open rate (highest first)
# MAGIC    - Returns semicolon-separated string
# MAGIC
# MAGIC These UDFs are now ready to be used as tools in the MLFlow 3.0 agent.