from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="llm-judge-streamlit",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.32.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
        "python-multipart>=0.0.6",
        "openai>=1.0.0",
        "groq>=0.3.0",
        "boto3>=1.28.0",
        "python-magic>=0.4.27",
        "python-magic-bin>=0.4.14; sys_platform == 'win32'",
        "PyYAML>=6.0.1",
        "PyPDF2>=3.0.0",
        "python-docx>=1.0.0",
    ],
    python_requires=">=3.9",
    description="A Streamlit application for evaluating and comparing LLM outputs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Pritam Nikam",
    author_email="pritam.nikam@gmail.com",
    url="https://github.com/pritamnikam/docu-judge-streamlit-langchain",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
