
CREATE OR REPLACE TABLE catalog.schema.company_info (
    company_id STRING,
    company_name STRING,
    company_description STRING,
    industry STRING,
    created_at TIMESTAMP
) USING DELTA
TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true');
