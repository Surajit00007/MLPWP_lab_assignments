# IMDb Sentiment Classification — Lab Assignment 5

This project compares SimpleRNN, LSTM, Bidirectional LSTM, and GRU models for IMDb movie-review sentiment classification.

## Run in Google Colab

1. Open `lab_assignment_5.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (optional, but recommended).
3. Run the notebook cells in order. The notebook installs its Python packages and downloads the IMDb dataset through TensorFlow/Keras.

The notebook trains and evaluates all four models, reports classification metrics, plots training curves and confusion matrices, performs error analysis, and saves the comparison and trained models under `imdb_outputs/`.

## Dependencies

The notebook installs dependencies in its first setup cell. For a local Python environment, install the packages listed in `requirements.txt`.
