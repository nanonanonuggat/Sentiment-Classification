from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

MAX_FEATURES = 20000
MAX_LEN = 200

def build_lstm_model():
    model = Sequential([
        Embedding(MAX_FEATURES, 128, input_length=MAX_LEN),
        LSTM(128, dropout=0.2, recurrent_dropout=0.2),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model