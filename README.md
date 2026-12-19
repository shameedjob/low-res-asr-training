# active-lowres-asr-training
## Instructions
Use this repository to compare training strategies for ASR using the CORAAL corpus.
Prepare the training data using data_segmentation.ipynb, then use the scripts in data_exploration to train and evaluate the ranking strategies.

Most of our scripts were run on colab using a runtime with a T4 GPU.

## Script descriptions
### Training
- `finetuning/wav2vec2_compared_finetune.ipynb`: fine-tunes wav2vec2 on the top `PERCENT` of one ranked set. Upload `metrics.py`, `eval.csv` and `<SET>.csv` to `/content`
- `finetuning/wav2vec2_multi_split_finetune.ipynb`: runs every selection method over the extra speaker splits
- Predictions go in `data/training_predictions/`
- `result_scripts/corpus_metrics.py`: calculates corpus level WER, PER, and Dialect Word Accuracy.
- `result_scripts/bootstrap_significance.py`: paired speaker-level bootstrap of each method vs. random
- `result_scripts/get_data.py`: compares a fine-tuned prediction to the baseline

### Data Exploration
- `data_exploration/rank_speakers.py`: zero shot WER per speaker.
- `data_exploration/spearman.py`: generates a full ranking correlation of the speakers between each combination of strategies.
- `data_exploration/wav2vec2_comparison.py`: WER/PER of the fine-tuned models on the eval set
- `data_exploration/icc.py`: ICC helper used by the scripts above
- Run from the repo root, e.g. `python -m data_exploration.rank_speakers`

### Setup
- Python packages: `pandas numpy scipy nltk g2p_en torch transformers datasets librosa soundfile kenlm sentencepiece huggingface_hub regex`
- `paths.py`: folder paths for the output and input scripts `data/` and `results/`
- `coraal_metadata.ipynb`: builds `data/CORAAL_transcripts.csv`
- Selection scores:
  - `data_selection_ngram.ipynb`: LM surprisal
  - `data_selection_model_uncertainty.ipynb`: model uncertainty, and phonetic variational uncertainty.
  - `sample_collect.py`: diversity and dialect features
- `data_segmentation.ipynb`: holds out the eval speakers and writes the ranked sets to `data/training_sets_speaker_split*/`
- `metrics.py`: shared WER, CER and PER