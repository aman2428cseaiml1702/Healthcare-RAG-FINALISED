# Google Colab T4 GPU Fine-Tuning Instructions

1. Open [Google Colab](https://colab.research.google.com/) and upload `Medical_NLI_GPU_Finetuning.ipynb`.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Click **Runtime -> Run all**.
4. Upload `MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip` when prompted.
5. Note: This notebook evaluates **Gold-Evidence NLI** performance (not End-to-End RAG retrieval). Checkpoints are saved to a unique timestamped directory in Google Drive (`/MyDrive/Medical_NLI_Colab_Checkpoints/mdeberta_v3_med_nli_<timestamp>/`) and exported to `MEDICAL_NLI_TRAINED_RESULTS.zip`.
