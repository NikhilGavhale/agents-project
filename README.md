# Multi-PDF RAG

A Streamlit app for asking questions about multiple PDFs, with page citations,
document scoping, a pipeline inspector, and spoken answers.

## Run locally

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\my_agent\requirements.txt
.\.venv\Scripts\streamlit.exe run .\my_agent\agent.py
```

By default, the app uses Ollama at `http://localhost:11434` with the
`llama3.2`, `qwen2.5:0.5b`, and `nomic-embed-text` models. To use a hosted
OpenAI API locally, create `.streamlit/secrets.toml` from
`.streamlit/secrets.toml.example` and set your own API key.

## Deploy privately to Streamlit Community Cloud

1. Create a **private** GitHub repository. From this project root, push the
   files (the `.gitignore` excludes `.venv/`, PDFs, `.env` files, and
   `.streamlit/secrets.toml`):

   ```powershell
   git init
   git add .
   git commit -m "Prepare Multi-PDF RAG for deployment"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USER>/<YOUR_REPOSITORY>.git
   git push -u origin main
   ```

2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository and set the main file to `my_agent/agent.py`.
3. In the app's **Advanced settings → Secrets**, paste the contents of
   `.streamlit/secrets.toml.example`, replacing `OPENAI_API_KEY` with your own
   key. Never put the real key in GitHub or in this README.
4. Deploy the app. In the app's **Sharing** settings, keep visibility set to
   specific people and invite only the accounts that should access the PDFs.

See Streamlit's [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)
and [private sharing guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
for current account and access requirements.

The deployed app uses OpenAI for embeddings and answers. PDF text chunks are
sent to OpenAI during indexing; questions and selected passages (including
source filenames and page numbers) are sent to OpenAI to generate answers.
OpenAI API usage may incur charges; configure usage limits in your provider
account and review its data-handling terms.
Answer audio uses the browser's built-in speech synthesis, with browser
default, female, or male voice preferences when matching voices are available.
Voice matching depends on the names of voices installed in the browser. The app
does not record or transcribe microphone input. PDFs and embeddings remain in
the current Streamlit session and do not persist between sessions or server
restarts.

Each PDF upload is limited to 50 MB. For durable per-user libraries, a later
production phase should add authenticated user accounts and private persistent
storage (for example, PostgreSQL with pgvector and encrypted object storage).
