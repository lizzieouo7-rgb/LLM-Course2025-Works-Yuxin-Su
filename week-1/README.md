# Week 1: LLM Foundations and Tokenization

This repository contains the materials for Week 1, focusing on the mathematical foundations of Large Language Models (LLMs) and the implementation of various tokenization techniques. 

## Author
**Yuxin Su** 

## Structure

Lab 1 - Tokenizer 

This directory contains the core experiments with sub-word tokenization algorithms. 

* **Python Scripts**:

`lab1_sentencepiece.py`: Implements SentencePiece, which treats text as a raw character stream for lossless, language-independent tokenization. 

`lab2_transformers.py`: Focuses on Transformer-based processing and related tokenization logic. 

* **Models and Data**:

`bpe_model.model / .vocab`: Trained Byte Pair Encoding (BPE) model files that merge frequent symbol pairs to solve the Out-of-Vocabulary (OOV) problem. 

`unigram_model.model / .vocab`: Trained Unigram Language Model files that retain an optimal vocabulary by removing low-probability symbols. 

`corpus.txt`: The training corpus used to generate the tokenization models. 

* **Environment**:

`venv/`: Virtual environment containing the necessary dependencies for the lab scripts.

### Documentation

* **Reflection Report 1.pdf**: A comprehensive report covering the evolution of LLMs from N-grams and RNNs to Transformers, as well as an analysis of modern tokenizers like tiktoken and SentencePiece. 

* **LLM-Course Lecture 1.pdf**: Course lecture slides.