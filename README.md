# Speech to Score: Grammar Scoring Engine
 
Predicts a grammar score from 0 to 5 for a spoken audio clip.
 
**Kaggle leaderboard: rank 58 of 500+, score 0.3436**
 
## Problem
 
Each sample is a `.wav` file, mostly 45 to 60 seconds long, labelled with a MOS Likert grammar score. There are 769 training and 216 test clips. The competition is evaluated with Pearson correlation and RMSE.
 
## Approach
 
```
audio ─► 16 kHz mono, loudness normalised
          ├─► Whisper (small) transcript ─► RoBERTa-base embeddings ─┐
          └─► WavLM-base-plus embeddings (mean + std pooling) ───────┴─► Ridge, SVR, MLP ─► average
```
 
1. **Preprocessing:** resample to 16 kHz mono, remove DC offset and normalise loudness.
2. **Transcription:** Whisper `small`, prompted to keep fillers and repetitions. Clips not detected as English are re-run with English forced.
3. **Features:** frozen RoBERTa-base (text) and frozen WavLM-base-plus (audio). Selected middle layers are averaged.
4. **Models:** Ridge, SVR and a two-branch MLP on the combined features.
5. **Ensemble:** the three fused models are averaged and clipped to 0–5.
 
## Results
 
5-fold stratified cross-validation on the training set:
 
| Model | RMSE |
|---|---|
| Predict the mean (baseline) | 1.238 |
| Ridge, text only | 0.787 |
| Ridge, audio only | 0.555 |
| Ridge, text + audio | 0.526 |
| SVR, text + audio | 0.546 |
| MLP, text + audio | 0.528 |
| **Ensemble** | **0.51** |
 
Layer choices were explored using these same folds, so the scores may be slightly optimistic.
 
## What I learned
 
- Audio embeddings were much stronger than transcript embeddings alone.
- Adding text to audio still gave a small gain.
- The 37 clips labelled 0 differ clearly in their audio, which makes overall correlation look higher. On non-zero clips, Ridge text + audio has RMSE 0.534 and Pearson 0.851.
- Train and test reuse filenames for different clips, so cached features must be keyed by split and filename.
 
## Repository
 
| File | Contents |
|---|---|
| `mlp model.ipynb` | Main pipeline described above |
| `DeBERTA_LightGBM.ipynb` | Earlier approach using Distil-Whisper, DeBERTa-v3 and LightGBM |
 
## How to run
 
The notebooks were written for Google Colab with a GPU.
 
1. Put the competition data in Google Drive: `train/`, `test/`, `train.csv`, `test.csv` and `sample_submission.csv`.
2. Change `DATA_DIR` in the notebook to that folder.
3. Install `openai-whisper`, `transformers`, `librosa`, `soundfile`, `scikit-learn` and `torch`.
4. Run the cells in order. After the test transcript fix near the end, re-run the test embedding, prediction and submission cells.
 
The dataset is not included in this repository.
 
