# 🤖 AI Chatbot using LangGraph, Groq & Streamlit

An intelligent AI-powered chatbot built using **LangGraph, LangChain, Groq, and Streamlit**. The chatbot uses Groq's LLM inference to generate responses, supports tool calling, implemented **RAG and provides an interactive conversational experience through a Streamlit web interface.

The project demonstrates how to build an AI chatbot using an agent-based architecture with LangGraph and integrate external tools into the conversational workflow.

## 🚀 Features

- **AI-Powered Conversations:** Generate intelligent responses using Groq LLMs.
- **LangGraph Integration:** Manage chatbot execution through a graph-based workflow.
- **Tool Calling:** Allow the LLM to invoke available tools based on user queries.
- **Integrated rag:** Allow user to upload any document and it can answer from the document.
- **Interactive UI:** Simple and user-friendly interface built with Streamlit.
- **Streaming Responses:** Display AI-generated responses as they are produced.
- **Asynchronous Execution:** Use asynchronous LLM invocation for efficient processing.
- **Environment Configuration:** Securely manage API keys using environment variables.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Agent workflow and orchestration |
| LangChain | LLM integration and tool binding |
| Groq | LLM inference provider |
| Streamlit | Frontend and user interface |
| python-dotenv | Environment variable management |

## 📁 Project Structure

```text
chatbot_langGraph/
│
├── chatbot_frontend.py    # Streamlit user interface
├── chatbot_backend.py     # LangGraph workflow and chatbot logic
├── requirements.txt       # Project dependencies
├── .env                   # API keys (not committed)
├── .gitignore             # Files excluded from Git
└── README.md              # Project documentation
```

## ⚙️ Installation and Setup

Follow these steps to run the chatbot on your local machine.

### 1. Clone the Repository

Open your terminal or VS Code terminal and run:

```bash
git clone https://github.com/Deepesh-Kumar-Singh/Chatbot_Agent_langGraph.git
```

Navigate to the project directory:

```bash
cd Chatbot_Agent_langGraph
```

### 2. Create a Virtual Environment

Create a Python virtual environment:

```bash
python -m venv myenv
```

Activate it on Windows:

```bash
myenv\Scripts\activate
```

For Linux/macOS:

```bash
source myenv/bin/activate
```

### 3. Install Dependencies

Install all the required Python packages:

```bash
pip install -r requirements.txt
```

### 4. Get Your Groq API Key

The chatbot uses Groq for LLM inference.

1. Visit [Groq Console](https://console.groq.com/).
2. Create an account or sign in.
3. Generate an API key.
4. Copy your API key.

### 5. Configure Environment Variables

Create a `.env` file in the root directory of the project.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Important:** Replace `your_groq_api_key_here` with your actual API key. Never share or upload your `.env` file to GitHub.

### 6. Run the Chatbot

Start the Streamlit application:

```bash
streamlit run chatbot_frontend.py
```

The application will open in your default browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## 🧠 How It Works

The chatbot follows a graph-based execution workflow using LangGraph.

1. The user enters a query through the Streamlit interface.
2. The frontend sends the message to the chatbot backend.
3. LangGraph manages the conversation workflow.
4. Groq processes the request and generates a response.
5. If a tool is required, the LLM can request the appropriate tool.
6. The workflow executes the tool and returns its result to the LLM.
7. The final response is streamed back to the Streamlit interface.

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key required to access Groq LLM services |

## 🐛 Troubleshooting

**1. Groq API Authentication Error**

- Check whether your API key is correct.
- Ensure the `.env` file exists in the project root.
- Verify that `load_dotenv()` is called in your backend.

**2. Module Not Found Error**

Install the project dependencies:

```bash
pip install -r requirements.txt
```

**3. Streamlit Command Not
