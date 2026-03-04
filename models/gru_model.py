from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout

MAX_FEATURES = 20000
MAX_LEN = 200

def build_gru_model():
    model = Sequential([
        Embedding(MAX_FEATURES, 128, input_length=MAX_LEN),
        GRU(128, dropout=0.2, recurrent_dropout=0.2),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model