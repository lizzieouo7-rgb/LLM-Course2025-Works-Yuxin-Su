from llmsherpa.readers import LayoutPDFReader
from llama_index.llms.ollama import Ollama
from llama_index.core import Document, Settings


# Initialize LLM
# Using qwen2.5:7b is recommended for Chinese documents
llm = Ollama(model="qwen2.5:7b", request_timeout=120.0)

# Setup PDF Parser API (requires Docker)
llmsherpa_api_url = "http://localhost:5010/api/parseDocument?renderFormat=all"
pdf_reader = LayoutPDFReader(llmsherpa_api_url)

# --- 🟢 CHANGE 1: Update file path to the Alibaba report ---
pdf_url = "Alibaba.pdf"
print(f"Reading file: {pdf_url} ...")
# Read PDF
try:
    doc = pdf_reader.read_pdf(pdf_url)
except Exception as e:
    print(f"Error reading PDF: {e}")
    exit()

# --- 🟢 CHANGE 2: Load ALL sections to allow full-context retrieval ---
print("Extracting all sections and tables...")
full_context = ""

# Iterate through sections and tables to build context
for section in doc.sections():
    # include_children=True ensures we get text and tables within sections
    full_context += section.to_html(include_children=True, recurse=True) + "\n"

# Explicitly append tables again to reinforce table data visibility
for table in doc.tables():
    full_context += table.to_html() + "\n"

# Truncate context if necessary to fit context window (adjust based on hardware)
# M4 chip can handle a fair amount, 20000 chars is a safe baseline
context = full_context[:25000]

# --- 🟢 CHANGE 3: Test Table Reasoning (Financial Data) ---

print("\n=== Test 1: Information Retrieval from Tables ===")
# Question based on Page 5: Reconciliation of Net Income to Non-GAAP Net Income
# This tests if the model can read the specific reconciliation table.
question1 = "Based on the 'Reconciliation of Net Income to Non-GAAP Net Income' table, what were the amounts for 'Net Income' and 'Non-GAAP Net Income' for the six months ended September 30, 2025? Please provide the exact numbers in RMB."

print(f"Question: {question1}")
# Instruction: Read Chinese text, answer in English
resp1 = llm.complete(f"Read the provided Chinese document context carefully. Answer the following question in English: {question1}:\nContext:\n{context}")
print(f"Answer:\n{resp1.text}\n")


print("\n=== Test 2: Reasoning & Calculation ===")
# Question based on Page 2: Cash Flow analysis
# This requires finding two numbers and calculating the difference or verifying a total.
question2 = "According to the cash flow section, the Free Cash Flow was an outflow of 40,655 million RMB. What were the main reasons for the decrease in free cash flow compared to the previous year? Summarize based on the text."

print(f"Question: {question2}")
resp2 = llm.complete(f"Read the provided Chinese document context carefully. Answer the following question in English: {question2}:\nContext:\n{context}")
print(f"Answer:\n{resp2.text}")