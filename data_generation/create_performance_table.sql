
CREATE OR REPLACE TABLE catalog.schema.historical_performance (
    performance_id STRING,
    subject_line STRING,
    open_rate DOUBLE,
    customer_segment INT,
    campaign_date DATE,
    industry STRING
) USING DELTA
TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true');
