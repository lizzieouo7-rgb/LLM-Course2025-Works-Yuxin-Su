
# Week 6: LLM Applications - Multimodal, Reasoning, and Synthetic Data

This repository contains the materials for Week 6, focusing on advanced LLM use cases including multimodal alignment, complex table reasoning in financial reports, and the generation of synthetic data for robustness testing.

## Author

* **Yuxin Su** 



## File Structure

### 1. Task 1: Table Querying & Financial Analysis

This task addresses the challenges of analyzing complex tables within local Chinese/English bilingual financial PDFs.

* **`query_tables.py`**: An optimized script that iterates through all sections and explicitly appends table data (`doc.tables()`) to the context to improve the model's numerical sensitivity.


* **`Alibaba.pdf`**: The Alibaba 2025 Financial Interim Report used as the subject for complex cross-table reasoning and calculation tests.


* **Model Choice**: Utilizes **Qwen2.5-7B** for its superior performance in Chinese understanding and longer context window compared to Llama 3.



### 2. Task 2: Synthetic Data Generation

This task focuses on using LLMs to create human-like errors to test the robustness of search engines.

* **`synthetic_data.py`**: A script that prompts the LLM to generate three specific types of typos—**Omission**, **Transposition**, and **Phonetic**—while handling edge cases like all-caps abbreviations.

* **`web_search_queries.csv`**: A collection of example queries from various domains (map search, job search, etc.) used as the source for typo generation.

* **`synthetic_queries_results.csv`**: The resulting output containing original queries and their machine-generated typo variants.

### 3. Documentation & Reference

* **`Reflection Report of Week 6.pdf`**: A summary of learning outcomes regarding multimodal alignment, vision-based RAG (ColPali), and the "generate-verify" reasoning loops of rStar.


* **`Lecture Slides.pdf`**: Course materials covering Multimodal LLMs, Vector DBs, and Reasoning.


* **`requirements_short.txt`**: List of dependencies required to run the lab scripts.