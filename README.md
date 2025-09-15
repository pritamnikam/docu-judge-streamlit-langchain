# LLM Judge - Document Evaluation Tool

A Streamlit-based application for evaluating documents using various Large Language Models (LLMs) including OpenAI, Groq, and AWS Bedrock.

![LLM Judge Screenshot](https://via.placeholder.com/800x500.png?text=LLM+Judge+Screenshot)

## Features

- **Multiple LLM Providers**: Choose between OpenAI, Groq, or AWS Bedrock
- **Evaluation Modes**:
  - **Direct Evaluation**: Evaluate a document on its own merits
  - **Comparison**: Compare a document against a golden standard
- **Configurable Parameters**:
  - Temperature
  - Max tokens
  - Top-p sampling
  - Frequency penalty
  - Presence penalty
- **Detailed Results**:
  - Verdict (Pass/Fail/Needs Improvement)
  - Confidence score
  - Detailed explanation
  - Evaluation metrics

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- API keys for the LLM providers you want to use

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/llm-judge-streamlit.git
   cd llm-judge-streamlit
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the root directory with your API keys:
   ```env
   # Required for OpenAI
   OPENAI_API_KEY=your_openai_api_key
   
   # Required for Groq
   GROQ_API_KEY=your_groq_api_key
   
   # Required for AWS Bedrock
   AWS_ACCESS_KEY_ID=your_aws_access_key_id
   AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
   AWS_DEFAULT_REGION=your_aws_region
   
   # Optional: Debug mode (True/False)
   DEBUG=False
   LOG_LEVEL=INFO
   ```

## Usage

1. Start the Streamlit application:
   ```bash
   streamlit run app/main.py
   ```

2. Open your web browser and navigate to `http://localhost:8501`

3. Configure the settings in the sidebar:
   - Select your LLM provider and model
   - Choose the evaluation mode
   - Adjust advanced parameters if needed

4. Upload your document (and golden standard if using comparison mode)

5. Click the "Evaluate Document" button to start the evaluation

6. View the results, including the verdict, confidence score, and detailed explanation

## Project Structure

```
llm-judge-streamlit/
├── app/
│   ├── __init__.py
│   ├── config.py          # Application configuration
│   ├── main.py            # Main application entry point
│   ├── services/          # Business logic
│   │   ├── __init__.py
│   │   ├── evaluation.py  # Evaluation service
│   │   └── llm/           # LLM clients
│   │       ├── __init__.py
│   │       ├── base.py    # Base LLM client
│   │       ├── openai_client.py
│   │       ├── groq_client.py
│   │       ├── bedrock_client.py
│   │       └── factory.py # Client factory
│   └── ui/                # User interface components
│       ├── __init__.py
│       └── components/
│           ├── __init__.py
│           ├── sidebar.py # Sidebar components
│           └── results.py # Results display components
├── tests/                 # Unit and integration tests
├── .env.example          # Example environment variables
├── .gitignore
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Supported Models

### OpenAI
- gpt-4-turbo-preview (default)
- gpt-4
- gpt-3.5-turbo

### Groq
- mixtral-8x7b-32768 (default)
- llama2-70b-4096

### AWS Bedrock
- anthropic.claude-v2 (default)
- anthropic.claude-instant-v1
- amazon.titan-text-express-v1

## Configuration

You can customize the application by modifying the following environment variables in your `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | Your OpenAI API key | - |
| `GROQ_API_KEY` | Your Groq API key | - |
| `AWS_ACCESS_KEY_ID` | Your AWS access key ID | - |
| `AWS_SECRET_ACCESS_KEY` | Your AWS secret access key | - |
| `AWS_DEFAULT_REGION` | AWS region for Bedrock | us-east-1 |
| `DEBUG` | Enable debug mode | False |
| `LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) | INFO |

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Streamlit](https://streamlit.io/) for the awesome web framework
- [OpenAI](https://openai.com/), [Groq](https://groq.com/), and [AWS Bedrock](https://aws.amazon.com/bedrock/) for their LLM services
- [Pydantic](https://pydantic-docs.helpmanual.io/) for data validation and settings management

## Support

For support, please open an issue in the GitHub repository or contact the maintainers.
