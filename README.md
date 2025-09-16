# LLM Judge Streamlit

A Streamlit-based application for evaluating and comparing outputs from different Large Language Models (LLMs). This tool allows you to upload documents, process them through various LLM providers, and evaluate the results against a golden standard or predefined criteria.

## Features

- Support for multiple LLM providers (OpenAI, Groq, AWS Bedrock)
- Document upload and processing (TXT, PDF, DOCX, MD)
- Side-by-side comparison of LLM outputs
- Configurable evaluation metrics
- Simple and intuitive web interface
- Docker support for easy deployment

## Prerequisites

- Python 3.9+
- pip (Python package manager)
- API keys for the LLM providers you want to use

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/llm-judge-streamlit.git
   cd llm-judge-streamlit
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

1. Copy the example environment file and update it with your API keys:
   ```bash
   cp .env.example .env
   ```
   Edit the `.env` file and add your API keys.

## Usage

### Running Locally

```bash
streamlit run app/main.py
```

The application will be available at `http://localhost:8501`

### Running with Docker

1. Build the Docker image:
   ```bash
   docker-compose build
   ```

2. Start the container:
   ```bash
   docker-compose up -d
   ```

The application will be available at `http://localhost:8501`

## Project Structure

```
llm-judge-streamlit/
├── app/                    # Main application package
│   ├── services/           # Service layer (LLM clients, evaluation logic)
│   │   ├── __init__.py     # Package initialization
│   │   ├── evaluation.py   # Document evaluation logic
│   │   └── llm/           # LLM provider implementations
│   │       ├── __init__.py     # Package initialization
│   │       ├── base.py         # Base LLM client interface
│   │       ├── openai_client.py  # OpenAI client implementation
│   │       ├── groq_client.py   # Groq client implementation
│   │       ├── bedrock_client.py # AWS Bedrock client implementation
│   │       └── factory.py       # Factory for creating LLM clients
│   │
│   ├── ui/                 # UI components
│   │   ├── __init__.py     # Package initialization
│   │   └── components/     # Reusable UI components
│   │       ├── __init__.py
│   │       ├── sidebar.py  # Sidebar UI components
│   │       └── results.py  # Results display components
│   │
│   ├── __init__.py         # Package initialization
│   ├── config.py           # Application configuration
│   └── main.py             # Main application entry point
│
├── examples/               # Example documents for testing
│   ├── document1.md        # Sample document 1
│   ├── document2.md        # Sample document 2
│   └── golden_standard.md  # Example golden standard for comparison
│
├── tests/                  # Test files
│   ├── __init__.py         # Test package initialization
│   └── test_llm_service.py # Tests for LLM service functionality
│
├── .env.example            # Example environment variables configuration
├── .gitignore             # Git ignore rules
├── docker-compose.yml     # Docker Compose configuration
├── Dockerfile             # Docker configuration
├── LICENSE               # Project license
├── README.md             # Project documentation
├── requirements.txt      # Production dependencies
└── setup.py             # Package configuration and installation
```

## Development

### Setting up for Development

1. Install development dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```

2. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

### Running Tests

```bash
pytest
```

### Code Style

This project uses:
- Black for code formatting
- isort for import sorting
- flake8 for linting

Run the following commands to ensure code quality:

```bash
black .
isort .
flake8
```

## Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details on how to contribute to this project.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Uses multiple LLM providers including OpenAI, Groq, and AWS Bedrock
