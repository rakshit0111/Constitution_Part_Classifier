# Indian Constitution Part Classifier

A transformer-based text classification project that predicts which Part of the Constitution of India a legal sentence belongs to.

## Overview

This project fine-tunes `distilbert-base-uncased` using Hugging Face Transformers to classify constitutional text into Part labels (for example, Part I, Part II, Part III, etc.).

The notebook includes:
- Data loading and preprocessing
- Label encoding and stratified train/validation split
- Tokenization with DistilBERT tokenizer
- Model training with Hugging Face Trainer
- Evaluation with confusion matrix and classification report
- Optional weighted-loss training for class imbalance

## Project File

- `Indian_Constitution_Part_Classifier.ipynb` - End-to-end training, evaluation, and inference workflow

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers and Datasets
- Matplotlib, Seaborn
- WordCloud
- UMAP

## Dataset

The notebook expects CSV data containing at least:
- `text`: constitutional text snippet
- `part`: target constitutional Part label

In the current notebook, data is loaded from Google Drive paths such as:
- `/content/drive/MyDrive/data4 -mod.csv`
- `/content/drive/MyDrive/data.csv`

Update these paths if you run locally.

## How It Works

1. Load CSV and inspect class distribution.
2. Encode `part` labels using `LabelEncoder`.
3. Split data into train/validation sets with stratification.
4. Tokenize text using DistilBERT tokenizer (`max_length=256`).
5. Convert dataframes to Hugging Face `Dataset` objects.
6. Fine-tune `AutoModelForSequenceClassification`.
7. Evaluate using macro F1, precision, recall, confusion matrix, and classification report.
8. Run sample inference on curated constitutional examples.
9. (Optional) Re-train with weighted cross-entropy using a custom `WeightedTrainer`.

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -U pip
pip install pandas numpy matplotlib seaborn scikit-learn torch transformers datasets wordcloud umap-learn
```

If you plan to run in Jupyter:

```bash
pip install notebook ipykernel
```

## Running the Notebook

1. Open `Indian_Constitution_Part_Classifier.ipynb` in Jupyter or VS Code.
2. Ensure dataset paths are valid for your environment.
3. Run cells in order.
4. Start with baseline training (`Trainer`) and then optional weighted training (`WeightedTrainer`).
5. Review confusion matrix and classification reports to compare performance.

## Outputs

The notebook produces:
- Trained DistilBERT classifier checkpoints in `./results`
- Training logs in `./logs`
- Validation predictions and metrics
- Confusion matrix visualization
- Per-class precision/recall/F1 report
- Correct vs incorrect predictions plot (weighted training)

## Notes

- For better reproducibility, consider setting all random seeds (`numpy`, `torch`, and transformers training seed).
- If classes are highly imbalanced, weighted training may improve macro metrics.
- For faster experiments, reduce `num_train_epochs` or `max_length`.

## Future Improvements

- Add test set evaluation and cross-validation
- Add model checkpoint export and inference script
- Add hyperparameter tuning
- Try legal-domain pretrained transformers

## License

Add a license file (for example, MIT) before publishing the repository publicly.
