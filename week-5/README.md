
# Week 5: Retrieval-Augmented Generation (RAG) and Local Deployment

This repository contains the materials for Week 5, focusing on building and optimizing a Retrieval-Augmented Generation (RAG) system for processing professional Chinese documents on local hardware. 

## Author

* **Yuxin Su** 



## File Structure

### 1. Lab 5 - RAG Application & Scripts

This directory focuses on transforming a general English RAG pipeline into a robust tool for Chinese financial and economic analysis. 

* **Python Scripts & Notebooks**:
* `pdf_rag_ui.py`: A Gradio/Streamlit-based UI for the PDF RAG application, supporting local document uploads and real-time analysis. 


* `00_simple_local_rag_Chinese.ipynb`: Core implementation of the RAG pipeline, including PDF processing, vectorization, and retrieval logic. 




* **Data & Output**:
* `report.pdf`: The "China Monetary Policy Report" used for testing macroeconomic query accuracy. 

* `apache-solr-ref-guide-8.1.pdf`: reference material in original notebook for search and retrieval concepts.
* `text_chunks_and_embeddings_df.csv`: Exported dataframe containing processed text chunks and their corresponding vector embeddings. 




* **Dependencies**:
* `requirements.txt` / `requirements_week5_with_versions.txt`: Necessary libraries

### 2. Documentation

* **Reflection Report of Lab 5.pdf**: A detailed analysis of the RAG pipeline construction, covering embedding model selection, hardware acceleration, and chunking strategy comparisons. 


* **RAG - Week 5.pdf**: Course lecture slides. 
