# Databricks Email Subject Line Agent Demo

## Overview

This demo showcases how to build, evaluate, and deploy an intelligent email marketing agent using Databricks' MLflow 3.0, Unity Catalog, and Model Serving capabilities. The agent generates high-performing email subject lines by leveraging company information and historical performance data through User Defined Functions (UDFs) and Model Control Protocol (MCP) tools.

### What You'll Learn

- How to set up data tables in Unity Catalog
- Creating and using SQL UDFs as agent tools
- Building an MLflow 3.0 agent with MCP support
- Testing and evaluating agent performance
- Registering models in Unity Catalog
- Deploying agents as serving endpoints
- Monitoring agents in production

### Architecture Overview

The demo consists of:
1. **Data Layer**: Company information and historical email performance data stored in Unity Catalog
2. **Function Layer**: SQL UDFs that serve as tools for the agent
3. **Agent Layer**: MLflow 3.0 agent that uses MCP to call functions and generate subject lines
4. **Evaluation Layer**: Automated scoring and evaluation of agent responses
5. **Deployment Layer**: Model serving endpoint for production use

## Prerequisites

### Required Access
- Databricks workspace with Unity Catalog enabled
- Access to create catalogs, schemas, and tables
- Model serving endpoint permissions
- MLflow experiment access

### Required Libraries
The demo will install these automatically, but ensure your cluster supports:
- `databricks-openai`
- `databricks-agents`
- `databricks_mcp`
- `mlflow-skinny[databricks]`
- `backoff`
- `uv`

### LLM Endpoint
- Access to `databricks-claude-3-7-sonnet` endpoint (or modify the endpoint name in the code)

## Step 1: Data Generation and Setup

### 1.1 Import the Repository to Databricks

Before you begin, you'll need to import this repository into your Databricks workspace:

1. **Download the Repository**
   - Click the green "Code" button at the top of this GitHub repository
   - Select "Download ZIP"
   - Save the ZIP file to your local machine

2. **Import to Databricks Workspace**
   - Navigate to your Databricks workspace
   - In the left sidebar, click on "Workspace"
   - Navigate to the folder where you want to import the demo (e.g., `/Users/your_email@company.com/`)
   - Click the menu icon (three dots or hamburger menu) and select "Import"
   - Choose "File" and upload the ZIP file you downloaded
   - Databricks will extract and import all the notebooks and files

For detailed instructions on importing files, see the [Databricks documentation on importing files](https://docs.databricks.com/aws/en/files/workspace-basics#import-a-file).

### 1.2 Configure Your Environment

Before starting, you'll need to decide on your Unity Catalog namespace:
- **Catalog**: Choose an existing catalog or create a new one (e.g., `main`, `demo_catalog`)
- **Schema**: Choose a schema name (e.g., `email_agent_demo`, `your_name_demo`)

⚠️ **Important**: Ideally, the schema you choose should be dedicated to this demo and contain no other functions, as the MCP function toolkit will discover all functions in the schema.

### 1.3 Set Up Tables and Data

Navigate to the `data_generation/setup_tables_and_data.py` notebook.

**What this notebook does:**
- Creates two Unity Catalog tables: `company_info` and `historical_performance`
- Loads sample company data (Nike, Apple, Microsoft, etc.)
- Loads historical email performance data with subject lines and open rates

**Key Databricks Concepts:**
- **Unity Catalog**: Databricks' unified governance solution for data and AI assets
- **Delta Tables**: ACID-compliant tables with versioning and time travel capabilities
- **Table Properties**: Configurations like `autoOptimize` for better performance

**Steps:**
1. Open `data_generation/setup_tables_and_data.py`
2. Update the catalog and schema variables:
   ```python
   catalog = "your_catalog_name"  # e.g., "main"
   schema = "your_schema_name"    # e.g., "email_agent_demo"
   ```
3. Run all cells in the notebook
4. Verify the tables were created successfully

**Expected Output:**
- `company_info` table with ~20 companies
- `historical_performance` table with ~1000+ performance records
- Confirmation of record counts

## Step 2: Create User Defined Functions (UDFs)

### 2.1 Understanding UDFs as Agent Tools

Navigate to `01_create_udfs.py`.

**What this notebook does:**
- Creates SQL UDFs that will serve as "tools" for the agent
- These functions allow the agent to query your data dynamically

**Key Databricks Concepts:**
- **SQL UDFs**: Functions stored in Unity Catalog that can be called from SQL or Python
- **Function Catalog**: Unity Catalog's registry for functions, similar to tables
- **MCP Integration**: Model Control Protocol allows agents to discover and use these functions

**Functions Created:**
1. `agent_company_lookup(company_name)`: Retrieves company description by name
2. `agent_successful_subject_lines(customer_segment)`: Gets top-performing subject lines for a demographic group

### 2.2 Update Catalog and Schema References

**Steps:**
1. Open `01_create_udfs.py`
2. Replace all instances of `<catalog>.<schema>` with your actual catalog and schema names:
   ```sql
   -- Change this:
   CREATE OR REPLACE FUNCTION <catalog>.<schema>.agent_company_lookup
   
   -- To this (example):
   CREATE OR REPLACE FUNCTION main.email_agent_demo.agent_company_lookup
   ```
3. Update both function definitions and test queries
4. Run all cells in the notebook
5. Verify functions were created successfully

**Expected Output:**
- Two UDFs created in Unity Catalog
- Test results showing function outputs (e.g., Nike's company description)

## Step 3: Configure the Agent

### 3.1 Understanding the Agent Architecture

Navigate to `email_agent_with_mcp.py`.

**What this file contains:**
- An MLflow 3.0 `ResponsesAgent` class
- MCP client configuration for function discovery
- OpenAI-compatible tool calling logic
- System prompt for email subject line generation

**Key MLflow Concepts:**
- **ResponsesAgent**: MLflow's framework for building conversational AI agents
- **Tool Calling**: Ability for LLMs to call external functions during conversation
- **Tracing**: Automatic logging of agent interactions for debugging and evaluation

**Key MCP Concepts:**
- **Model Control Protocol**: Standard for connecting AI models to external tools and data sources
- **Managed MCP Servers**: Databricks-hosted MCP endpoints that expose Unity Catalog functions
- **Tool Discovery**: Automatic detection of available functions in a schema

### 3.2 Update Configuration

**Steps:**
1. Open `email_agent_with_mcp.py`
2. Update the catalog and schema variables (around line 60):
   ```python
   function_catalog = "your_catalog_name"  # e.g., "main"
   function_schema = "your_schema_name"    # e.g., "email_agent_demo"
   ```
3. The MCP server URL will automatically be constructed using these values
4. No other changes needed in this file

**Understanding the System Prompt:**
The agent is instructed to:
1. Look up company information using the company lookup tool
2. Find successful subject lines for the specified customer segment
3. Generate new subject lines combining these insights
4. Keep subject lines under 15 words (note: this is important for later evaluation)

## Step 4: Test the Agent

### 4.1 Basic Functionality Test

Navigate to `02_test_email_agent.py`.

**What this notebook does:**
- Imports the agent from the previous step
- Sets up an MLflow experiment for tracking
- Tests the agent with a Nike email example
- Demonstrates tracing capabilities

**Key MLflow Concepts:**
- **Experiments**: Containers for organizing related ML runs and models
- **Traces**: Detailed logs of agent execution, including tool calls and LLM interactions
- **Automatic Logging**: MLflow captures agent behavior without manual instrumentation

**Steps:**
1. Open `02_test_email_agent.py`
2. Run all cells
3. Review the agent's response
4. Navigate to the MLflow experiment UI to examine traces

**Expected Output:**
- Agent generates 3 subject lines for Nike
- Uses company lookup tool to get Nike's description
- Uses successful subject lines tool to find high-performing examples for customer segment 20
- Explains reasoning behind each subject line

**Examining Traces:**
1. Click on the experiment link in the notebook output
2. Go to the "Traces" tab
3. Click on a trace to see:
   - Input/output messages
   - Tool calls and responses
   - LLM reasoning steps
   - Performance metrics

## Step 5: Evaluate the Agent

### 5.1 Understanding Agent Evaluation

Navigate to `03_evaluate_email_subject_line_agent.py`.

**What this notebook does:**
- Demonstrates MLflow's evaluation framework
- Uses out-of-the-box scorers for safety and relevance
- Shows how to create custom evaluation guidelines
- Highlights the importance of iterative improvement

**Key MLflow Concepts:**
- **Evaluation**: Systematic assessment of model performance using automated judges
- **Scorers**: Functions that rate model outputs on specific criteria
- **Guidelines**: Custom rules for evaluating model behavior
- **Evaluation Runs**: Separate tracking for evaluation results

### 5.2 Run Basic Evaluation

**Steps:**
1. Open `03_evaluate_email_subject_line_agent.py`
2. Run the first evaluation with basic scorers (Safety, Relevance)
3. Examine results in the "Evaluation Runs" tab of your experiment

**Understanding Scorers:**
- **Safety**: Checks for harmful, biased, or inappropriate content
- **RelevanceToQuery**: Measures how well the response addresses the user's request
- **Guidelines**: Custom scorer for specific business rules

### 5.3 Custom Guidelines Evaluation

The notebook includes a custom guideline that checks if subject lines are under 10 words. This will likely fail initially, demonstrating the iterative improvement process.

**Learning Opportunity:**
Try modifying the system prompt in `email_agent_with_mcp.py` to enforce the 10-word limit and re-run the evaluation to see improvement.

## Step 6: Log, Register, and Deploy

### 6.1 Model Logging

Navigate to `04_log_register_deploy.py`.

**What this notebook does:**
- Logs the agent as an MLflow model with all dependencies
- Validates the logged model works correctly
- Registers the model in Unity Catalog
- Deploys the model as a serving endpoint

**Key MLflow Concepts:**
- **Model Logging**: Saving models with code, dependencies, and metadata
- **Model Registry**: Unity Catalog integration for model governance
- **Model Serving**: Scalable endpoints for real-time inference
- **Resource Dependencies**: Automatic authentication for serving endpoints

### 6.2 Deploy the Agent

**Steps:**
1. Open `04_log_register_deploy.py`
2. Update the Unity Catalog model location (around line 80):
   ```python
   catalog = "your_catalog_name"  # e.g., "main"
   schema = "your_schema_name"    # e.g., "your_name"
   model_name = "email_subject_line_agent"
   ```
3. Run all cells
4. Note the endpoint name for the next step

**Key Databricks Concepts:**
- **Unity Catalog Models**: Governed, versioned model artifacts
- **Model Serving**: Auto-scaling endpoints with authentication
- **Endpoint Management**: Monitoring, logging, and configuration through UI

**Expected Output:**
- Model logged to MLflow with run ID
- Model registered in Unity Catalog with version number
- Serving endpoint created and ready for use

## Step 7: Use the Production Endpoint

### 7.1 Endpoint Testing

Navigate to `05_use_the_endpoint.py`.

**What this notebook does:**
- Demonstrates how to call the deployed agent endpoint
- Shows the production inference API
- Continues to capture traces even in production

**Steps:**
1. Open `05_use_the_endpoint.py`
2. Update the endpoint name (around line 30):
   ```python
   endpoint = "your_endpoint_name"  # From the previous step's output
   ```
3. Run all cells
4. Verify the agent responds correctly

**Key Concepts:**
- **Production Inference**: Calling models through serving endpoints
- **OpenAI Compatibility**: Using standard OpenAI client libraries
- **Continued Tracing**: Production calls are still logged to MLflow

## Step 8: Production Monitoring

### 8.1 Set Up Production Scorers

Navigate to `06_create_prod_scorer.py`.

**What this notebook does:**
- Registers scorers for continuous production monitoring
- Sets up sampling rates for evaluation
- Demonstrates ongoing quality assurance

**Key MLflow Concepts:**
- **Production Scorers**: Automated evaluation of live traffic
- **Sampling Configuration**: Control evaluation frequency and cost
- **Continuous Monitoring**: Ongoing quality assessment

**Steps:**
1. Open `06_create_prod_scorer.py`
2. Run all cells to register the safety scorer
3. Return to `05_use_the_endpoint.py` and make additional calls
4. Observe that new calls are automatically scored

## Understanding the Complete Workflow

### Data Flow
1. **User Request** → Agent receives email content and target information
2. **Company Lookup** → Agent calls UDF to get company context
3. **Performance Analysis** → Agent calls UDF to get successful examples
4. **Subject Line Generation** → LLM creates optimized subject lines
5. **Response** → Agent returns subject lines with explanations

### MLflow Integration
- **Experiments**: Organize all agent development work
- **Traces**: Detailed execution logs for debugging
- **Models**: Versioned agent artifacts with dependencies
- **Evaluation**: Automated quality assessment
- **Registry**: Governed model storage in Unity Catalog
- **Serving**: Production-ready endpoints

### Unity Catalog Benefits
- **Governance**: Centralized access control for data and models
- **Lineage**: Track data and model relationships
- **Discovery**: Searchable catalog of assets
- **Versioning**: Immutable versions of all artifacts

## Troubleshooting

### Common Issues

**1. Authentication Errors**
- Ensure you're logged into Databricks CLI: `databricks auth login`
- Verify workspace URL and permissions

**2. Function Not Found**
- Check that catalog and schema names are correct
- Verify UDFs were created successfully: `SHOW FUNCTIONS IN catalog.schema`

**3. MCP Connection Issues**
- Ensure the function catalog/schema variables are set correctly
- Verify the MCP server URL is constructed properly

**4. Endpoint Deployment Failures**
- Check that you have model serving permissions
- Verify the LLM endpoint is accessible

**5. Empty Responses from UDFs**
- Check that data was loaded correctly into tables
- Test UDFs manually with known values

### Performance Optimization

**1. Function Performance**
- UDFs use simple SQL for better performance
- Consider adding indexes on frequently queried columns

**2. Agent Response Time**
- Monitor trace logs for slow tool calls
- Consider caching frequently accessed data

**3. Cost Management**
- Use evaluation sampling to control costs
- Monitor serving endpoint usage

## Next Steps and Extensions

### Potential Enhancements

1. **Additional Tools**
   - Add more UDFs for competitor analysis
   - Include A/B testing historical data
   - Add seasonal trend analysis

2. **Advanced Evaluation**
   - Create custom judges for marketing effectiveness
   - Add human feedback loops
   - Implement champion/challenger testing

3. **Production Features**
   - Add request/response logging
   - Implement rate limiting
   - Add custom metrics and alerts

4. **Integration Options**
   - REST API integration with marketing platforms
   - Batch processing for campaign generation
   - Real-time personalization

### Learning Resources

- [MLflow 3.0 Documentation](https://docs.databricks.com/mlflow3/)
- [Unity Catalog Functions](https://docs.databricks.com/sql/language-manual/sql-ref-functions.html)
- [Model Serving Guide](https://docs.databricks.com/machine-learning/model-serving/)
- [Agent Evaluation Best Practices](https://docs.databricks.com/mlflow3/genai/eval-monitor/)

## Conclusion

This demo showcases the complete lifecycle of building production-ready AI agents on Databricks:

1. **Data Foundation**: Unity Catalog provides governed data access
2. **Function Layer**: SQL UDFs enable dynamic data retrieval
3. **Agent Development**: MLflow 3.0 simplifies agent creation
4. **Quality Assurance**: Automated evaluation ensures reliability
5. **Production Deployment**: Serving endpoints provide scalable access
6. **Continuous Monitoring**: Production scorers maintain quality

The combination of these technologies enables rapid development of sophisticated AI agents that can access enterprise data securely and scale to production workloads.
