from llama_index.llms.ollama import Ollama
import pandas as pd
import os
import re

# 1. Initialize LLM (Using your locally installed Qwen)
# Set a longer request_timeout to prevent timeouts during generation
llm = Ollama(model="qwen2.5:7b", request_timeout=120.0)

def generate_typos_with_llm(query):
    """
    Use LLM to generate three specific types of typos:
    1. Omission (Missing letter)
    2. Transposition (Swapped letters)
    3. Phonetic (Phonetically similar but misspelled)
    """
    # Robustness: Skip short abbreviations (e.g., JFK, NBC)
    if len(query) <= 3 and query.isupper():
        return [query, query, query]

    prompt = (
        f"Task: Generate 3 different misspelling variants for the search query: '{query}'.\n"
        "Requirements:\n"
        "1. Variant 1 should have a missing letter (Omission).\n"
        "2. Variant 2 should have swapped letters (Transposition).\n"
        "3. Variant 3 should be phonetically similar but spelled wrong (Phonetic).\n"
        "Output format:\n"
        "1. [Variant 1]\n"
        "2. [Variant 2]\n"
        "3. [Variant 3]\n"
        "Do not output anything else, just the numbered list."
    )

    try:
        response = llm.complete(prompt)
        text = response.text
        
        # Use regex to extract content after 1. 2. 3.
        variants = re.findall(r'\d+\.\s*(.+)', text)
        
        # If extraction fails (model didn't follow format), use original query as fallback
        while len(variants) < 3:
            variants.append(query)
            
        # Clean up extra spaces or quotes
        clean_variants = [v.strip().strip('"').strip("'") for v in variants[:3]]
        return clean_variants

    except Exception as e:
        print(f"Error generating for '{query}': {e}")
        return [query, query, query]

def main():
    input_file = 'web_search_queries.csv'
    output_file = 'synthetic_queries_results.csv'

    # Check input file
    if not os.path.exists(input_file):
        print(f"❌ Error: {input_file} not found")
        return

    print(f"Reading {input_file} ...")
    df = pd.read_csv(input_file)
    
    # Compatibility: If no header, assume first column is 'query'
    if 'query' not in df.columns:
        df.rename(columns={df.columns[0]: 'query'}, inplace=True)

    print(f"Starting typo generation using Qwen model ({len(df)} queries in total)...")
    print("This may take a while, please wait...\n")

    results = []
    
    # Iterate through queries
    for index, row in df.iterrows():
        original_query = str(row['query'])
        print(f"[{index+1}/{len(df)}] Processing: {original_query}")
        
        variants = generate_typos_with_llm(original_query)
        
        results.append({
            "Original": original_query,
            "Omission_Typo": variants[0],
            "Transposition_Typo": variants[1],
            "Phonetic_Typo": variants[2]
        })

    # Save results
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_file, index=False)
    
    print("\n✅ Task completed!")
    print(f"Results saved to: {output_file}")
    print("Preview of first 5 rows:")
    print(output_df.head())

if __name__ == "__main__":
    main()