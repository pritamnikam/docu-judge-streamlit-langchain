from setuptools import setup, find_packages

setup(
    name="llm-judge-streamlit",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.32.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
        "openai>=1.0.0",
        "groq>=0.3.0",
        "boto3>=1.28.0",
    ],
    python_requires=">=3.8",
)
