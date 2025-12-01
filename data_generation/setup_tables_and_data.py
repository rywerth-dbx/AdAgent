# Databricks notebook source
# MAGIC %md
# MAGIC # Setup Tables and Load Data
# MAGIC
# MAGIC This notebook creates the company_info and historical_performance tables and loads all data into them.
# MAGIC
# MAGIC **Parameters:**
# MAGIC - `catalog`: The catalog name 
# MAGIC - `schema`: The schema name 
# MAGIC

# COMMAND ----------

# Get widget values
catalog = ""
schema = ""
spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"USE {catalog}.{schema}")
print(f"Using catalog: {catalog}")
print(f"Using schema: {schema}")


# COMMAND ----------

import os

# Get the directory where this notebook is located
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
notebook_dir = os.path.dirname(notebook_path)

print(f"Notebook directory: {notebook_dir}")

def read_and_replace_sql(filename):
    """
    Read SQL file and replace hardcoded catalog.schema with dynamic values
    """
    file_path = f"/Workspace{notebook_dir}/{filename}"
    
    try:
        with open(file_path, 'r') as f:
            sql = f.read()
        
        # Replace hardcoded catalog.schema with dynamic values
        sql = sql.replace('catalog.schema', f'{catalog}.{schema}')
        
        return sql
    except Exception as e:
        print(f"Error reading {filename}: {str(e)}")
        raise


# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Create Tables
# MAGIC

# COMMAND ----------

# Create company_info table
print("Creating company_info table...")
sql = read_and_replace_sql("create_company_table.sql")
spark.sql(sql)
print("✓ company_info table created successfully")


# COMMAND ----------

# Create historical_performance table
print("Creating historical_performance table...")
sql = read_and_replace_sql("create_performance_table.sql")
spark.sql(sql)
print("✓ historical_performance table created successfully")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Insert Company Data
# MAGIC

# COMMAND ----------

# Insert company data
print("Inserting company data...")
sql = read_and_replace_sql("insert_companies.sql")
spark.sql(sql)
print("✓ Company data inserted successfully")

# Verify row count
count = spark.sql(f"SELECT COUNT(*) as count FROM {catalog}.{schema}.company_info").collect()[0]['count']
print(f"  Total companies: {count}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Insert Performance Data (Multiple Batches)
# MAGIC

# COMMAND ----------

# Insert performance data in batches
print("Inserting performance data...")

batch_files = [
    "insert_performance_batch_1.sql",
    "insert_performance_batch_2.sql",
    "insert_performance_batch_3.sql",
    "insert_performance_batch_4.sql",
    "insert_performance_batch_5.sql",
    "insert_performance_batch_6.sql",
    "insert_performance_batch_7.sql",
    "insert_performance_batch_8.sql",
    "insert_performance_batch_9.sql",
    "insert_performance_batch_10.sql"
]

for i, batch_file in enumerate(batch_files, 1):
    print(f"  Processing batch {i} of {len(batch_files)}...")
    sql = read_and_replace_sql(batch_file)
    spark.sql(sql)
    print(f"  ✓ Batch {i} completed")

print("✓ All performance data inserted successfully")

# Verify row count
count = spark.sql(f"SELECT COUNT(*) as count FROM {catalog}.{schema}.historical_performance").collect()[0]['count']
print(f"  Total performance records: {count}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC

# COMMAND ----------

# Display summary
print("="*60)
print("SETUP COMPLETE")
print("="*60)
print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print()

# Show table information
print("Tables created:")
tables_df = spark.sql(f"SHOW TABLES IN {catalog}.{schema}")
display(tables_df)

print()
print("Record counts:")
company_count = spark.sql(f"SELECT COUNT(*) as count FROM {catalog}.{schema}.company_info").collect()[0]['count']
performance_count = spark.sql(f"SELECT COUNT(*) as count FROM {catalog}.{schema}.historical_performance").collect()[0]['count']

print(f"  company_info: {company_count:,} records")
print(f"  historical_performance: {performance_count:,} records")
