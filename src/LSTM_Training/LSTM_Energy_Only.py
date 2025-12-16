import random
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import pickle
import math
from tensorflow.keras.losses import LogCosh
from sklearn.metrics import mean_absolute_error, mean_squared_error

numeric_cols = ['energy(kWh/hh)']
timesteps = 48
features = 1

def LoadAndProcessCSV(path="../../formatted_data.csv"):
    df = pd.read_csv(path)
    print(df.columns.tolist())

    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    df.dropna(subset=numeric_cols, inplace=True)

    households = {}
    for house_id, group in df.groupby('LCLid'):
        group = group.sort_values('datetime')
        households[house_id] = group[numeric_cols].values
    return households


def makeScalerAndNormalizeData(households):
    scalers = {}

    for i, col in enumerate(numeric_cols):
        all_vals = np.concatenate([house[:, i] for house in households.values()]).reshape(-1, 1)
        scaler = MinMaxScaler((0, 1))
        scaler.fit(all_vals)
        scalers[col] = scaler

        for key in households:
            households[key][:, i] = scaler.transform(households[key][:, i].reshape(-1, 1)).flatten()

    with open("scalers.pkl", "wb") as f:
        pickle.dump(scalers, f)

    return households, scalers

def create_sequences(data):
    X, Y = [], []
    for i in range(len(data) - timesteps):
        X.append(data[i:i + timesteps])
        Y.append(data[i + timesteps][0])
    return np.array(X), np.array(Y).reshape(-1, 1)

def stackHouseholds(localHouseholds):
    all_X, all_Y = [], []
    for key in localHouseholds:
        Xh, Yh = create_sequences(localHouseholds[key])
        all_X.append(Xh)
        all_Y.append(Yh)

    X = np.vstack(all_X)
    Y = np.vstack(all_Y)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    return X, Y

def predict_house(households, scalers, model):
    print("Predicting...")

    first = list(households.keys())[0]
    data = households[first]

    X_seq, Y_seq = create_sequences(data)

    pred_scaled = model.predict(X_seq)
    real_scaled = Y_seq

    pred_energy = scalers['energy(kWh/hh)'].inverse_transform(pred_scaled)
    real_energy = scalers['energy(kWh/hh)'].inverse_transform(real_scaled)

    plt.figure(figsize=(10, 5))
    plt.plot(real_energy, label="True Energy")
    plt.plot(pred_energy, label="Predicted Energy")
    plt.legend()
    plt.title("Energy Prediction")
    plt.xlabel("Timestep")
    plt.ylabel("Energy (kWh/hh)")
    plt.show()


def evaluate_recursive_prediction(data_dict, scalers, model, timesteps=48, steps=24):
    results = {}

    for house_name, data in data_dict.items():
        if len(data) < timesteps + steps:
            print(f"Skipping {house_name}: not enough data.")
            continue

        # Build windows
        X, Y = [], []
        for i in range(len(data) - (timesteps + steps) + 1):
            X.append(data[i:i + timesteps])
            Y.append(data[i + timesteps:i + timesteps + steps, 0])  # only energy
        X = np.array(X)
        Y = np.array(Y)

        # Normalize X (only energy)
        X_scaled = scalers['energy(kWh/hh)'].transform(X.reshape(-1, 1)).reshape(X.shape)

        # Recursive predictions
        preds_scaled = np.zeros((len(X_scaled), steps, 1))

        for w in range(len(X_scaled)):
            window = X_scaled[w].copy()

            for s in range(steps):
                X_input = window.reshape(1, timesteps, 1)
                pred_energy_scaled = model.predict(X_input, verbose=0)[0][0]

                preds_scaled[w, s, 0] = pred_energy_scaled

                # Shift window and append prediction
                window = np.vstack([window[1:], [pred_energy_scaled]])

        # Inverse transform predictions
        preds = scalers['energy(kWh/hh)'].inverse_transform(preds_scaled.reshape(-1, 1)).reshape(preds_scaled.shape)

        true_energy = Y

        # Metrics
        mae_energy = np.mean([mean_absolute_error(true_energy[w], preds[w, :, 0]) for w in range(len(preds))])
        rmse_energy = np.mean([math.sqrt(mean_squared_error(true_energy[w], preds[w, :, 0])) for w in range(len(preds))])

        results[house_name] = {
            "predictions": preds,
            "true": true_energy,
            "mae_energy": mae_energy,
            "rmse_energy": rmse_energy
        }

        # Plot example
        sample = random.randint(0, len(preds) - 1)
        true = true_energy[sample]
        pred = preds[sample, :, 0]

        plt.figure(figsize=(10, 4))
        plt.plot(true, label="True Energy")
        plt.plot(pred, label="Predicted Energy")
        plt.title(f"{house_name} — Energy Forecast")
        plt.legend()
        plt.show()

        print(f"\n📊 {house_name} — Metrics")
        print(f"MAE:  {mae_energy:.4f}")
        print(f"RMSE: {rmse_energy:.4f}")

    return results


def predictHousehold(dataPath="../../prediction_Data.csv", scalerPath="scalers.pkl", modelPath="lstm_energy_model.keras"):
    testHouseholds = LoadAndProcessCSV(dataPath)

    with open(scalerPath, "rb") as f:
        scalers = pickle.load(f)

    from tensorflow.keras.models import load_model
    model = load_model(modelPath)

    evaluate_recursive_prediction(testHouseholds, scalers, model, timesteps=48, steps=24)

if __name__ == "__main__":
    print("Starting single-output LSTM training (energy only)...")

    households = LoadAndProcessCSV("../../formatted_data_1200.csv")
    households, scalers = makeScalerAndNormalizeData(households)

    X, Y = stackHouseholds(households)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(timesteps, features)),
        Dropout(0.2),
        LSTM(32, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=LogCosh()
    )

    model.fit(X, Y, epochs=30, batch_size=64, validation_split=0.2)

    model.save("lstm_energy_model.keras")

    print("Training done — running test prediction...")
    predictHousehold()
