# Email Subject Line Agent

An intelligent email marketing agent built on Databricks that generates high-performing email subject lines using company data, historical performance metrics, and external context through MCP (Model Context Protocol) integration.

## Overview

This project demonstrates how to build, deploy, and use an MLflow 3.0 agent that:

- Looks up company information from Unity Catalog tables
- Analyzes historical subject line performance by customer segment
- Integrates with external MCP tools (like You.com) for additional context
- Generates optimized email subject lines tailored to specific audiences

## Architecture

The agent leverages:

- **Databricks**: For data storage, compute, and model serving
- **Unity Catalog**: For storing company data and historical performance metrics
- **MLflow 3.0**: For agent orchestration, logging, and deployment
- **Unity Catalog Functions (UDFs)**: Custom SQL functions as agent tools
- **MCP Protocol**: Integration with external tools and APIs
- **Claude 3.7 Sonnet**: LLM for intelligent subject line generation

## Project Structure

```
AdAgent/
├── email_agent.py                          # Core agent implementation (UC tools only)
├── email_agent_with_mcp.py                 # Extended agent with MCP support
├── 01_create_udfs.py                       # Creates Unity Catalog functions
├── 02_test_email_agent.py                  # Tests the agent locally
├── 03_evaluate_email_subject_line_agent.py # Evaluation workflow
├── 04_log_register_deploy.py               # MLflow logging and deployment
├── 05_use_the_endpoint.py                  # Example endpoint usage
├── data_generation/                        # SQL scripts for demo data
│   ├── create_company_table.sql
│   ├── create_performance_table.sql
│   ├── insert_companies.sql
│   ├── insert_performance_batch_*.sql
│   └── setup_tables_and_data.py
└── README.md
```

## Prerequisites

- Databricks workspace with Unity Catalog enabled
- Access to a Databricks model serving endpoint (e.g., `databricks-claude-3-7-sonnet`)
- Python 3.9+
- Required permissions:
  - CREATE FUNCTION on Unity Catalog schema
  - USE CATALOG and USE SCHEMA on Unity Catalog
  - CREATE MODEL on MLflow Model Registry
  - Manage serving endpoints

## Setup Instructions

### 1. Set Up Demo Data

Run the SQL scripts in the `data_generation/` folder to create sample tables:

```sql
-- Create tables
CREATE TABLE <catalog>.<schema>.company_info (
  company_name STRING,
  company_description STRING
);

CREATE TABLE <catalog>.<schema>.historical_performance (
  subject_line STRING,
  customer_segment INT,
  open_rate DOUBLE
);
```

Or use the provided setup script:

```bash
python data_generation/setup_tables_and_data.py
```

### 2. Create Unity Catalog Functions

Run `01_create_udfs.py` to create the UDFs that serve as agent tools:

- `agent_company_lookup(company_name)` - Returns company descriptions
- `agent_successful_subject_lines(customer_segment)` - Returns top-performing subject lines

**Note**: Update the `<catalog>` and `<schema>` placeholders in the SQL code with your actual catalog and schema names.

### 3. Configure the Agent

Update the following in `email_agent.py` or `email_agent_with_mcp.py`:

```python
# Update UC function names to match your catalog/schema
UC_TOOL_NAMES = [
    "your_catalog.your_schema.agent_company_lookup",
    "your_catalog.your_schema.agent_successful_subject_lines"
]

# Update LLM endpoint if different
LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"
```

### 4. Test the Agent Locally

Run `02_test_email_agent.py` to verify the agent works:

```python
test_request = {
    "input": [
        {
            "role": "user", 
            "content": """
            Write 5 subject lines for the email copy about Nike's new Air Zoom Nova
            for Customer Segment group 20 that generate the highest open rates
            """
        }
    ]
}

response = AGENT.predict(test_request)
```

### 5. Log, Register, and Deploy

Run `04_log_register_deploy.py` to:

1. Log the agent as an MLflow model
2. Register it to Unity Catalog
3. Deploy it as a serving endpoint

```python
# Log the model
logged_agent_info = mlflow.pyfunc.log_model(
    name="email_subject_line_agent",
    python_model="email_agent.py",
    input_example=input_example,
    resources=resources,
)

# Register to Unity Catalog
uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, 
    name=UC_MODEL_NAME
)

# Deploy
deployment_info = agents.deploy(UC_MODEL_NAME, version)
```

## Usage

### Query the Agent

Once deployed, you can interact with the agent:

```python
from databricks import agents

response = agents.query(
    endpoint_name="email_subject_line_agent",
    input={
        "input": [{
            "role": "user",
            "content": "Write subject lines for Nike promoting new running shoes to Customer Segment 20"
        }]
    }
)
```

### Example Queries

**Example 1: Nike Running Shoes**
```
Write 5 subject lines for Nike's new Air Zoom Nova running shoes 
for Customer Segment group 20 that generate the highest open rates
```

**Example 2: Case-Shannon Tech Solutions**
```
Generate email subject lines for Case-Shannon company promoting 
their new technology solutions to Customer Segment group 15
```

**Example 3: General Promotion**
```
Create subject lines for a promotional email about 'Summer sale - up to 50% off' 
for Nike targeting Customer Segment group 35
```

## Agent Workflow

When you query the agent, it follows this process:

1. **Company Lookup**: Uses `agent_company_lookup()` to retrieve company information
2. **Performance Analysis**: Calls `agent_successful_subject_lines()` to find historically successful patterns for the target segment
3. **External Context** (MCP version): Optionally queries external tools like You.com for current company information
4. **Generation**: Combines all insights to create 5 optimized subject line options
5. **Explanation**: Provides reasoning for why each subject line should perform well

## MCP Integration (Optional)

The `email_agent_with_mcp.py` version extends the agent with MCP tool support for richer context:

### Managed MCP Servers

```python
MANAGED_MCP_SERVER_URLS = [
    f"{host}/api/2.0/mcp/external/ryanw-you-mcp",
]
```

### Custom MCP Servers

```python
CUSTOM_MCP_SERVER_URLS = [
    "https://<custom-mcp-app-url>/mcp"
]
```

MCP tools allow the agent to access real-time data, external APIs, and custom integrations.

## Key Features

- **Data-Driven**: Leverages historical performance data to inform subject line generation
- **Context-Aware**: Understands company background and industry context
- **Segment-Specific**: Tailors subject lines to specific customer demographics
- **Extensible**: Easy to add new tools via Unity Catalog Functions or MCP
- **Production-Ready**: Full MLflow lifecycle from development to deployment
- **Traceable**: Built-in MLflow tracing for debugging and monitoring

## Dependencies

See `requirements.txt` for the complete list. Key dependencies include:

- `mlflow` - Model management and deployment
- `databricks-sdk` - Databricks API client
- `databricks-openai` - UC function toolkit
- `databricks-agents` - Agent deployment utilities
- `databricks_mcp` - MCP protocol integration
- `openai` - LLM client interface
- `backoff` - Retry logic for API calls

## Development

### Running Tests

```bash
python 02_test_email_agent.py
```

### Evaluation

Run `03_evaluate_email_subject_line_agent.py` to evaluate agent performance on a test dataset.

### Monitoring

After deployment, monitor your agent in:
- Databricks AI Playground
- MLflow UI for traces and metrics
- Serving endpoint monitoring dashboard

## Troubleshooting

**Issue**: UDFs not found
- Verify catalog and schema names in `UC_TOOL_NAMES`
- Check permissions on Unity Catalog functions

**Issue**: LLM endpoint errors
- Verify endpoint name and availability
- Check model serving endpoint permissions

**Issue**: MCP connection failures
- Verify MCP server URLs are accessible
- Check OAuth configuration for custom MCP servers

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is provided as-is for demonstration purposes.

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

## Additional Resources

- [Databricks MLflow Documentation](https://docs.databricks.com/mlflow/)
- [Unity Catalog Functions](https://docs.databricks.com/sql/language-manual/sql-ref-functions.html)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [MLflow 3.0 Agents](https://mlflow.org/docs/latest/llms/agents/index.html)

