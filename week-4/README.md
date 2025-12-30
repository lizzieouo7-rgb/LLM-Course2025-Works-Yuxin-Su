
# Week 4: LLM Fine-Tuning (SFT and DPO)

This repository contains the materials for Week 4, focusing on the practical application of Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) using the **Qwen2.5-0.5B** model.

## Author

* **Yuxin Su** 



## File Structure

### 1. Lab Documents and Reports (`Lab_docs_n_report/`)

This folder contains the core results and scripts used to transition from cloud-based training to local execution on a Mac environment.

* **Scripts**:
* `finetune_sft.py`: Implementation of Supervised Fine-Tuning using the **pirate-ultrachat-10k** dataset.


* `finetune_dpo.py`: Implementation of Direct Preference Optimization using the **Orca** dataset for logic alignment.


* `compare_sft.py` / `compare_dpo.py`: Testing scripts to evaluate model performance before and after training.




* **Visuals & Documentation**:
* `training_loss.png`: Visual representation of the downward loss trend during the pirate-style training session (from 2.57 to approx. 2.2).


* **LLM-Reflection Report of Lab 4.pdf**: Detailed documentation of the fine-tuning process, technical hurdles, and performance analysis.





### 2. Interactive Notebooks

* **`supervised_finetuning.ipynb`**: The initial experimental notebook for SFT.
* **`Fine_tune_a_Mistral_7b_model_with_DPO.ipynb`**: Exploration of DPO training techniques originally designed for Mistral models.
