# Hybrid CNN-RNN Epigenetic Protein (EP) Classifier

Implements the architecture from Figure 1: Input -> Conv1D (Convolutional layer)
-> MaxPooling1D (Pooling layer) -> Bidirectional LSTM (Recurrent Neural Network)
-> Dense (Fully Connected layer) -> Output layer (EP / Non-EP), fed by AAC, DPC,
DDE, and PseAAC sequence features.

## Files
- `features.py` — AAC, DPC, DDE, PseAAC feature extraction from raw sequences
- `train_model.py` — full pipeline: parse FASTA, extract features, build/train/evaluate model
- `cnn_rnn_ep_model.keras` — trained model weights
- `metrics.json` — final test-set metrics
- `training_results.png` — accuracy/loss curves + confusion matrix

## IMPORTANT — data caveat
Because of this, the reported numbers do not match the 1,804/452 split you
described from the paper. To reproduce that split exactly, you'll need a
properly labeled 2,256-sequence dataset (1,113 EP / 1,143 Non-EP).

## Results on held-out test set (251 sequences)
See metrics.json / training_results.png for full numbers.

## Requirements
`pip install tensorflow-cpu scikit-learn numpy`

## Run
`python3 train_model.py`
