from data.preprocess import load_imdb_data
from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model
from sklearn.metrics import classification_report, confusion_matrix
import time
import numpy as np
import tensorflow as tf
import random

# ===== RANDOM SEED (REPRODUCIBILITY) =====
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

EPOCHS = 5
BATCH_SIZE = 128

x_train, y_train, x_test, y_test = load_imdb_data()

# ===== LSTM =====
print("Training LSTM...")
lstm_model = build_lstm_model()

start = time.time()
history_lstm = lstm_model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2
)
lstm_time = time.time() - start
lstm_model.save("lstm_model.h5")

# ===== GRU =====
print("Training GRU...")
gru_model = build_gru_model()

start = time.time()
history_gru = gru_model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2
)
gru_time = time.time() - start
gru_model.save("gru_model.h5")

print(f"LSTM training time: {lstm_time:.2f} seconds")
print(f"GRU training time: {gru_time:.2f} seconds")


# ===== LSTM Evaluation =====
y_pred_lstm = (lstm_model.predict(x_test) > 0.5).astype("int32").flatten()
print("LSTM Classification Report:")
print(classification_report(y_test, y_pred_lstm))

# ===== GRU Evaluation =====
y_pred_gru = (gru_model.predict(x_test) > 0.5).astype("int32").flatten()
print("GRU Classification Report:")
print(classification_report(y_test, y_pred_gru))

print("LSTM Parameters:", lstm_model.count_params())
print("GRU Parameters:", gru_model.count_params())

import matplotlib.pyplot as plt

plt.plot(history_lstm.history['val_accuracy'], label='LSTM')
plt.plot(history_gru.history['val_accuracy'], label='GRU')
plt.title('Validation Accuracy Comparison')
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.show()