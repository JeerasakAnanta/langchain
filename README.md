# langchain

A small learning project that builds a Retrieval Augmented Generation (RAG) app with [LangChain](https://python.langchain.com/). The script loads a blog post, splits and indexes it, then answers a question about it with an OpenAI chat model.

## Features

- Loads a web page (Lilian Weng's "LLM Powered Autonomous Agents" post) with `WebBaseLoader` and keeps only the post title, header and content.
- Splits the text into chunks (size 1000, overlap 200) with `RecursiveCharacterTextSplitter`.
- Embeds the chunks with `OpenAIEmbeddings` and stores them in a Chroma vector store.
- Retrieves relevant chunks and answers the hard-coded question "What is Task Decomposition?" using `gpt-3.5-turbo` and the `rlm/rag-prompt` prompt from LangChain Hub.

## Tech stack

Python, LangChain (`langchain`, `langchain_community`, `langchain_chroma`, `langchain-openai`, `langchainhub`), Chroma, BeautifulSoup4, python-dotenv, OpenAI API.

## Project structure

```
.
├── main.py            # RAG pipeline
├── requirement.txt    # Python dependencies
└── README.md
```

## Installation

```bash
git clone https://github.com/JeerasakAnanta/langchain.git
cd langchain
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirement.txt
```

Create a `.env` file in the project root containing your OpenAI API key (never commit this file):

```
OPENAI_API_KEY=<your-openai-api-key>
```

## Usage

```bash
python main.py
```

The script prints the model's answer and then `Done!`. To ask a different question or use a different page, edit the `rag_chain.invoke(...)` call and the `web_paths` value in `main.py`.
