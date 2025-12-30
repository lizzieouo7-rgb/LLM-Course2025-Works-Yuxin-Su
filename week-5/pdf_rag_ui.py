import streamlit as st
import os
import torch
import tempfile
import pymupdf4llm
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------
# 1. Configuration and Model Loading
# ---------------------------------------------------------

st.set_page_config(page_title="RAG Macro Analyst", layout="wide")
st.title("📊 RAG LLM Macroeconomic Analysis Assistant (Qwen + BGE)")

# Auto-detect device (Prioritize CUDA/MPS)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
st.sidebar.info(f"Running on: {device.upper()}")

@st.cache_resource
def load_models():
    """
    Load Embedding and LLM models.
    Cached to avoid reloading on every interaction.
    """
    # 1. Load Embedding Model (BAAI/bge-m3)
    print(f"[INFO] Loading Embedding Model...")
    embed_model = SentenceTransformer("BAAI/bge-m3", device=device)
    
    # 2. Load LLM (Qwen/Qwen2.5-1.5B-Instruct)
    # Using 1.5B model for speed on local hardware
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"[INFO] Loading LLM: {model_id}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # Select precision based on device
    torch_dtype = torch.float16 if device != "cpu" else torch.float32
    if device == "mps":
        torch_dtype = torch.bfloat16
        
    llm_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    
    return embed_model, tokenizer, llm_model

# Initialize models
try:
    with st.spinner("Loading AI Models (Qwen-1.5B + BGE-M3)..."):
        embed_model, tokenizer, llm_model = load_models()
    st.sidebar.success("✅ Models Loaded")
except Exception as e:
    st.error(f"Failed to load models: {e}")
    st.stop()

# ---------------------------------------------------------
# 2. PDF Processing Logic (Markdown Conversion)
# ---------------------------------------------------------

def process_pdf_to_chunks(uploaded_file):
    """
    Save uploaded file to temp, convert to Markdown, and split into chunks.
    """
    # Streamlit file object needs to be saved to disk for pymupdf4llm
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        # 1. Convert to Markdown (Preserves tables and structure)
        md_text = pymupdf4llm.to_markdown(tmp_path)
        
        # 2. Sliding Window Chunking
        chunks = []
        chunk_size = 800  # Larger chunk size for macro reports
        overlap = 150
        
        start = 0
        text_len = len(md_text)
        
        while start < text_len:
            end = start + chunk_size
            chunk_text = md_text[start:end]
            
            # Filter out short noise
            if len(chunk_text.strip()) > 50:
                chunks.append({
                    "content": chunk_text,
                    "source": uploaded_file.name
                })
            
            if end >= text_len:
                break
            
            start += (chunk_size - overlap)
            
        return chunks
        
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def create_embeddings(chunks):
    """Generate embeddings for text chunks."""
    texts = [item["content"] for item in chunks]
    # Force embedding generation on CPU to ensure compatibility if VRAM is tight
    embeddings = embed_model.encode(texts, convert_to_tensor=True, device="cpu") 
    return embeddings

# ---------------------------------------------------------
# 3. UI Interaction Logic
# ---------------------------------------------------------

# A. File Upload Section
uploaded_file = st.sidebar.file_uploader("Upload PDF (Supports macro research reports/financial statements)", type=["pdf"])

if uploaded_file:
    # Check if reprocessing is needed
    if "last_uploaded" not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
        with st.spinner("Parsing PDF (Converting to Markdown)..."):
            # 1. Process and Chunk
            chunks = process_pdf_to_chunks(uploaded_file)
            st.session_state.chunks = chunks
            
            # 2. Generate Embeddings
            embeddings = create_embeddings(chunks)
            st.session_state.embeddings = embeddings
            
            st.session_state.last_uploaded = uploaded_file.name
            st.success(f"Successfully processed {len(chunks)} text chunks!")
            
    # B. Q&A Section
    st.divider()
    
    # Preset questions for quick testing
    col1, col2, col3 = st.columns(3)
    if col1.button("通胀形势判断"):
        st.session_state.query_input = "报告对当前通胀形势和物价走势的判断是什么？"
    if col2.button("货币政策基调"):
        st.session_state.query_input = "下一阶段货币政策的主要思路和基调是什么？"
    if col3.button("信贷投向"):
        st.session_state.query_input = "报告提到重点支持哪些领域（如科技、绿色）？"

    # Input field
    if "query_input" not in st.session_state:
        st.session_state.query_input = ""
        
    query = st.text_input("Please enter your analysis command:", value=st.session_state.query_input)
    
    if st.button("Starting Analysis", type="primary"):
        if query and "embeddings" in st.session_state:
            with st.spinner("🔍 Retrieving and generating the analysis report..."):
                # --- 1. Retrieval ---
                # Encode query on CPU
                query_embedding = embed_model.encode(query, convert_to_tensor=True, device="cpu")
                
                # Ensure embeddings are on CPU for dot product
                target_embeddings = st.session_state.embeddings
                if target_embeddings.device.type != 'cpu':
                    target_embeddings = target_embeddings.cpu()
                
                # Calculate scores
                scores = util.dot_score(query_embedding, target_embeddings)[0]
                
                # Get Top-K
                k = min(5, len(st.session_state.chunks))
                top_results = torch.topk(scores, k=k)
                
                # Extract context
                retrieved_content = []
                for idx in top_results.indices:
                    item = st.session_state.chunks[idx.item()]
                    retrieved_content.append(item["content"])
                
                context_text = "\n\n".join([f"--- 片段 {i+1} ---\n{txt}" for i, txt in enumerate(retrieved_content)])
                
                # Show retrieved context in expander
                with st.expander("View the original text snippet referenced by Language Model (Markdown)"):
                    st.markdown(context_text)

                # --- 2. Build Prompt (Qwen Format) ---
                base_prompt = f"""你是一位资深的宏观经济研究员。请依据参考片段回答指令。

【参考片段】：
{context_text}

【分析指令】：
{query}

请用中文回答，逻辑清晰，不要编造："""

                messages = [{"role": "user", "content": base_prompt}]
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                # --- 3. Generation ---
                input_ids = tokenizer(final_prompt, return_tensors="pt").to(llm_model.device)
                input_len = input_ids.input_ids.shape[1]
                
                outputs = llm_model.generate(
                    **input_ids,
                    max_new_tokens=512,
                    do_sample=True,      
                    temperature=0.1,     
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                # --- 4. Slice and Decode ---
                # Only decode the new tokens (removing the prompt)
                generated_tokens = outputs[0][input_len:]
                final_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
                
                # --- 5. Display Result ---
                st.markdown("### 📝 Analysis Report")
                st.markdown(final_answer)

else:
    st.info("👈 Please upload a PDF file in the sidebar first.")