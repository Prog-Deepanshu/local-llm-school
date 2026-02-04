"""
app_with_named_saves.py
Local LLM chat app with:
 - session memory
 - custom chat name prompt on save
 - structured JSON with 'role'/'content'
 - optional Chroma KB and DuckDuckGo search
"""

import os, json, datetime, requests, fitz
import gradio as gr
from ddgs import DDGS

# =============== CONFIG ====================
ENABLE_KB = False
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"
WEB_SEARCH_ENABLED = True
MAX_WEB_RESULTS = 4
CHAT_HISTORY = []        # list of {'role':..., 'content':...}
MAX_HISTORY_TURNS = 6
SAVED_DIR = "saved_chats"
os.makedirs(SAVED_DIR, exist_ok=True)

# =============== Optional KB (off by default) ===============
if ENABLE_KB:
    import chromadb
    from chromadb.config import Settings
    chroma_client = chromadb.Client(
        Settings(chroma_db_impl="duckdb+parquet", persist_directory="chroma_db")
    )
    try:
        chroma_collection = chroma_client.get_collection("school_knowledge")
    except Exception:
        chroma_collection = chroma_client.create_collection("school_knowledge")
else:
    chroma_client = chroma_collection = None

# =============== Helper Functions ==========================
def read_pdf(file):
    try:
        doc = fitz.open(file.name)
        text = "".join(page.get_text() for page in doc)
        return text[:20000]
    except Exception as e:
        print("[ERROR] read_pdf:", e)
        return ""

def safe_web_search(query, max_results=MAX_WEB_RESULTS):
    if not WEB_SEARCH_ENABLED:
        return ""
    print(f"[INFO] web search for: {query}")
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title, body, href = r.get("title",""), r.get("body",""), r.get("href","")
                results.append(f"{title} - {body} ({href})")
    except Exception as e:
        print("[ERROR] DuckDuckGo search failed:", e)
    print("[DEBUG] fetched results:", len(results))
    return "\n\n".join(results)

def query_kb(prompt_text, n_results=3):
    if not ENABLE_KB or not chroma_collection:
        return ""
    try:
        res = chroma_collection.query(query_texts=[prompt_text], n_results=n_results)
        docs = res.get("documents", [[]])[0]
        return "\n\n".join(docs)
    except Exception as e:
        print("[ERROR] query_kb:", e)
        return ""

def build_prompt(user_input, file_text="", use_web=False, kb_context=""):
    history_text = ""
    for msg in CHAT_HISTORY[-MAX_HISTORY_TURNS:]:
        history_text += f"{msg['role'].capitalize()}: {msg['content']}\n"
    doc_block = f"---DOCUMENT---\n{file_text}\n---END---\n" if file_text else ""
    kb_block = f"---KB---\n{kb_context}\n---END KB---\n" if kb_context else ""
    web_block, web_info = "", ""
    if use_web and not file_text:
        web_info = safe_web_search(user_input)
        if web_info.strip():
            web_block = f"---WEB---\n{web_info}\n---END WEB---\n"
    full_prompt = (
        "You are a helpful local assistant.\n"
        f"{history_text}{doc_block}{kb_block}{web_block}"
        f"User: {user_input}\nAI:"
    )
    print("="*60)
    print(full_prompt[:800])
    print("="*60)
    return full_prompt, web_info

def send_to_ollama(prompt):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False},
            timeout=240,
        )
        r.raise_for_status()
        return r.json().get("response", "")
    except Exception as e:
        return f"[ERROR contacting Ollama: {e}]"

# =============== File I/O ===================
def list_saved_chats():
    files = [f for f in os.listdir(SAVED_DIR) if f.endswith(".json")]
    files.sort(reverse=True)
    return [""] + files

def load_chat_file(filename):
    if not filename:
        return [], {}
    path = os.path.join(SAVED_DIR, filename)
    try:
        data = json.load(open(path, encoding="utf-8"))
        hist = data.get("history", [])
        # convert old [user,bot] pairs to new dict format if needed
        if hist and isinstance(hist[0], list):
            converted = []
            for u,b in hist:
                converted.append({"role":"user","content":u})
                converted.append({"role":"assistant","content":b})
            hist = converted
        return hist, data
    except Exception as e:
        print("[ERROR] load_chat_file:", e)
        return [], {}

def save_chat_file(history, chat_name="untitled_chat", meta=None, add_to_kb=False):
    safe_name = chat_name.strip().replace(" ","_") or "untitled"
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{safe_name}_{ts}.json"
    path = os.path.join(SAVED_DIR, fname)
    payload = {
        "timestamp": ts,
        "chat_name": chat_name,
        "history": history,
        "meta": meta or {}
    }
    json.dump(payload, open(path,"w",encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[INFO] Chat saved -> {path}")
    if add_to_kb and ENABLE_KB:
        for i,msg in enumerate(history):
            if msg["role"] == "assistant":
                chroma_collection.add(
                    documents=[msg["content"]],
                    metadatas=[{"source":fname,"index":i}],
                    ids=[f"{fname}_{i}"],
                )
        chroma_client.persist()
        print("[INFO] Added to KB")
    return fname

# =============== MAIN CHAT =================
def _format_for_chatbot():
    return CHAT_HISTORY

def chat_with_ai(user_input, upload_file, use_web, save_cb, add_kb_cb, load_fname, chat_name):
    global CHAT_HISTORY
    if load_fname:
        CHAT_HISTORY, _ = load_chat_file(load_fname)
        return f"[INFO] Loaded chat {load_fname}.", _format_for_chatbot()

    file_text = read_pdf(upload_file) if upload_file else ""
    kb_ctx = query_kb(user_input, 3)
    prompt, web_info = build_prompt(user_input, file_text, use_web, kb_ctx)
    model_resp = send_to_ollama(prompt)

    CHAT_HISTORY.append({"role":"user","content":user_input})
    CHAT_HISTORY.append({"role":"assistant","content":model_resp})
    if len(CHAT_HISTORY) > 400:
        CHAT_HISTORY = CHAT_HISTORY[-400:]

    saved_fname = None
    if save_cb:
        saved_fname = save_chat_file(CHAT_HISTORY, chat_name, {"via":"Gradio"}, add_to_kb=add_kb_cb)

    if web_info:
        model_resp += "\n\n[Web search snippets used — see console.]"
    if saved_fname:
        model_resp += f"\n\n[Chat saved as {saved_fname}]"

    return model_resp, _format_for_chatbot()

# =============== GRADIO UI =================
def refresh_list(): return gr.update(choices=list_saved_chats())

with gr.Blocks() as demo:
    gr.Markdown("# 🧠 Local LLM Chat with Named Saves + Structured History")
    with gr.Row():
        with gr.Column(scale=3):
            user_in = gr.Textbox(lines=3, label="Your question")
            file_in = gr.File(label="Upload PDF (optional)", file_types=[".pdf"])
            use_web = gr.Checkbox(label="Use Web Search", value=False)
            save_cb = gr.Checkbox(label="Save this chat", value=False)
            chat_name_in = gr.Textbox(label="Chat name (when saving)", value="my_chat", interactive=True)
            add_kb_cb = gr.Checkbox(label="Also add to Knowledge Base", value=False, visible=ENABLE_KB)
            load_dd = gr.Dropdown(choices=list_saved_chats(), label="Load saved chat", value="")
            load_btn = gr.Button("Load Chat")
            send_btn = gr.Button("Send")
            refresh_btn = gr.Button("Refresh list")
        with gr.Column(scale=2):
            chat_box = gr.Chatbot(label="Chat History", height=500)
            output_box = gr.Textbox(label="Model output")

    refresh_btn.click(refresh_list, None, [load_dd])

    load_btn.click(
        lambda f: chat_with_ai("", None, False, False, False, f, ""),
        inputs=[load_dd],
        outputs=[output_box, chat_box],
    )

    send_btn.click(
        lambda u,f,w,s,a,n: chat_with_ai(u,f,w,s,a,"",n),
        inputs=[user_in,file_in,use_web,save_cb,add_kb_cb,chat_name_in],
        outputs=[output_box,chat_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
