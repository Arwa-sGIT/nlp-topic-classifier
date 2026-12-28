# What Were People Arguing About Before Social Media?

Topic classification on the 20 Newsgroups corpus - 1990s online discussion
groups, the ancestors of today's forums. Four topics: computer graphics,
hockey, space, and Middle East politics.

![Confusion matrix](reports/figures/confusion_matrix.png)

## Results
- 2,341 training / 1,558 test documents (headers, footers and quotes removed
  so the model learns content, not metadata).
- TF-IDF + Logistic Regression: **accuracy 0.911, macro-F1 0.911**.
- TF-IDF + Naive Bayes baseline: accuracy 0.910 - nearly as good, far simpler.
- Hardest topic: Space (F1 0.87), confused with graphics/politics vocabulary;
  easiest: Hockey (F1 0.94), thanks to distinctive team/player names.
- Top words per topic are exported to `data/processed/top_words_by_topic.csv` -
  a quick sanity check that the model learned the right things.

## Run
```bash
pip install -r requirements.txt
python src/main.py
python -m pytest tests/ -q
```
Dataset downloads automatically via scikit-learn on first run.

## Limitations
1990s English text; four well-separated topics are easier than real-world
messy categories. A next step would be a transformer model - and checking
whether it actually beats this baseline enough to justify the cost.
