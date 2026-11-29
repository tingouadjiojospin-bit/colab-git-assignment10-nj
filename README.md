# Sentiment Analysis of Amazon Alexa Reviews (NLP)

**Student:** NGOUADJIO Jospin | **Lesson 10: Natural Language Processing**

This project classifies Amazon Alexa customer reviews as **positive** or **negative**. It uses classic NLP techniques and a fine-tuned **BERT** model.

## Dataset
- **Amazon Alexa Reviews** from Kaggle ([sid321axn/amazon-alexa-reviews](https://www.kaggle.com/sid321axn/amazon-alexa-reviews)). The file `amazon_alexa.tsv` is included in this repository.
- 3,150 reviews with 5 columns: `rating`, `date`, `variation`, `verified_reviews` and `feedback`. The target is `feedback`: 1 = positive, 0 = negative.
- The classes are imbalanced: about 92% of the reviews are positive.

## What the notebook does
1. **Preprocessing:** handles missing and empty reviews, drops `date` and `rating`, one-hot encodes `variation`, and cleans the text (lower case, letters only, stop words removed but negations kept).
2. **Feature engineering:** creates Bag of Words (CountVectorizer), TF-IDF (unigrams and bigrams) and **Word2Vec** embeddings (gensim). The embeddings are visualized with **PCA and t-SNE**.
3. **Traditional models:**
   - Random Forest on Bag of Words.
   - **Logistic Regression** and **Linear SVM** on TF-IDF, tuned with **GridSearchCV** (5-fold stratified cross-validation, macro F1).
4. **Large language model:** fine-tunes **BERT** (`bert-base-uncased`, Hugging Face Transformers) for 2 epochs with a weighted loss.
5. **Evaluation:** accuracy, precision, recall, F1-score and ROC-AUC, plus confusion matrices, ROC curves, a performance chart and a feature importance chart.
6. **Deployment strategy:** how to serve, monitor and maintain the model.

## How to run the notebook
1. Open the notebook in Google Colab: [Open in Colab](https://colab.research.google.com/github/tingouadjiojospin-bit/colab-git-assignment10-nj/blob/main/Lesson_10_assignment_NGOUADJIO_Jospin.ipynb)
2. Select a GPU with **Runtime > Change runtime type > T4 GPU**. BERT fine-tuning needs a GPU.
3. Click **Runtime > Run all**.
   - The notebook first tries to mount Google Drive and read `MyDrive/amazon_alexa.tsv`. If the file is not there, it downloads the dataset from this repository automatically.
   - `gensim` is installed automatically in the first code cell.
   - A full run takes a few minutes on a T4 GPU.

**Run it locally (optional):**
```bash
git clone https://github.com/tingouadjiojospin-bit/colab-git-assignment10-nj.git
cd colab-git-assignment10-nj
pip install pandas numpy matplotlib seaborn scikit-learn gensim torch transformers jupyter
jupyter notebook
```
The `google.colab` Drive cell only works in Colab. When it runs locally, it fails and the notebook downloads the dataset instead.

## Files
| File | Description |
|------|-------------|
| `Lesson_10_assignment_NGOUADJIO_Jospin.ipynb` | Notebook with all the code and results |
| `amazon_alexa.tsv` | Dataset |
| `README.md` | This file |
