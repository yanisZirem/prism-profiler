"""
Software Name: Profiler
Author: Yanis Zirem
Email : yanis.zirem@yahoo.com / yanis.zirem@univ-lille.fr
Creation Date: 15/01/2025
Last Updated: 05/03/2026
Version: 1.2.0

Context:
This module is part of the "Profiler" project, originally developed for a web version (https://prism-profiler.univ-lille.fr) and now adapted for a desktop version (profiler_desktop_GUI).
It is designed for archiving on Zenodo and integration into GitHub releases.

License: l’Agence pour la Protection des Programmes IDDN (InterDeposit Digital Number) : FR2 .0013 .0300044 .0005 .S6 .C7 .20258 .0009 .312301
Citation:
If Profiler or this module (a part of Profiler) is used in a publication, please cite:
Zirem, Y. (2025). Profiler: an open web platform for multi-omics analysis. Journal of Bioinformatics. [DOI or Zenodo/GitHub link available in the article].

Links:
- GitHub temporary Repository: https://github.com/yanisZirem/Profiler_v1_requests_datatests
"""



import profiler_perf  # noqa: F401 — budget CPU centralisé, à importer avant tensorflow
from types import SimpleNamespace
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go


# ─────────────────────────────────────────────────────────────────────────────
# TensorFlow / Keras — chargés à la PREMIÈRE utilisation (Profiler 1.2.9)
# ─────────────────────────────────────────────────────────────────────────────
# `import tensorflow` coûte plusieurs secondes. Avant la 2.0 il était exécuté
# au démarrage de l'application, que l'utilisateur fasse du deep learning ou
# non. Maintenant il n'a lieu que quand un modèle DL est réellement construit.
_K = None


def _keras():
    global _K
    if _K is None:
        import tensorflow as tf  # noqa: F401
        # mixed_float16 only pays off on a GPU with tensor cores; on CPU,
        # configure_tensorflow() caps TF's own thread pools instead of letting
        # them fight sklearn/joblib for every core (see profiler_perf.py).
        profiler_perf.configure_tensorflow()
        from tensorflow.keras.models import Sequential, Model
        from tensorflow.keras.layers import (Dense, Conv1D, Flatten, Dropout,
            BatchNormalization, GlobalAveragePooling1D, LSTM, GRU)
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import Callback

        class ProgressBarCallback(Callback):
            def __init__(self, progress_bar):
                super().__init__()
                self.progress_bar = progress_bar

            def on_epoch_end(self, epoch, logs=None):
                self.progress_bar.progress((epoch + 1) / self.params['epochs'])

        _K = SimpleNamespace(
            Sequential=Sequential, Model=Model, Dense=Dense, Conv1D=Conv1D,
            Flatten=Flatten, Dropout=Dropout, BatchNormalization=BatchNormalization,
            GlobalAveragePooling1D=GlobalAveragePooling1D, LSTM=LSTM, GRU=GRU,
            Adam=Adam, Callback=Callback, ProgressBarCallback=ProgressBarCallback)
    return _K



def build_mlp(input_shape, num_classes, learning_rate):
    K = _keras()
    Sequential, Dense, Dropout, Adam = K.Sequential, K.Dense, K.Dropout, K.Adam
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_shape,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_cnn(input_shape, num_classes,learning_rate):
    K = _keras()
    Sequential, Dense, Dropout, Adam = K.Sequential, K.Dense, K.Dropout, K.Adam
    Conv1D, BatchNormalization, Flatten = K.Conv1D, K.BatchNormalization, K.Flatten
    model = Sequential([
        Conv1D(32, kernel_size=3, activation='relu', input_shape=(input_shape, 1)),
        BatchNormalization(),
        Conv1D(64, kernel_size=3, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_rnn(input_shape, num_classes,learning_rate):
    K = _keras()
    Sequential, Dense, Dropout, Adam, LSTM = K.Sequential, K.Dense, K.Dropout, K.Adam, K.LSTM
    model = Sequential([
        LSTM(64, input_shape=(input_shape, 1), return_sequences=True),
        Dropout(0.3),
        LSTM(32),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model



def compare_DL(models_results):
    df = pd.DataFrame({
        'Model': list(models_results.keys()),
        'Accuracy': [res['accuracy_mean'] for res in models_results.values()],
        'F1 Score': [res['f1_mean'] for res in models_results.values()]
    })
    fig = px.bar(df, x="Model", y=["Accuracy", "F1 Score"], barmode="group", title="Deep Learning Model Comparison")
    return fig



def display_model_results(model, X_test, y_test, history, label_encoder):
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    y_test_decoded = label_encoder.inverse_transform(y_test)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)

    st.write("Classification Report:")
    st.text(classification_report(y_test_decoded, y_pred_decoded, zero_division=0))

    st.write("Confusion Matrix:")
    cm = confusion_matrix(y_test_decoded, y_pred_decoded, labels=label_encoder.classes_)
    fig_cm = px.imshow(
        cm, x=list(label_encoder.classes_), y=list(label_encoder.classes_),
        labels=dict(x="Predicted", y="Actual", color="Count"),
        color_continuous_scale="Blues", text_auto=True, aspect="auto",
        title="Confusion Matrix"
    )
    fig_cm.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10),
                         plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_cm, use_container_width=True)
    st.session_state["_report_dl_confusion_matrix"] = ("plotly", fig_cm)

    accuracy = accuracy_score(y_test_decoded, y_pred_decoded)
    st.markdown(f"**Accuracy**: {accuracy:.4f}")


    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(y=history.history['loss'], mode='lines', name='Train Loss'))
    fig_loss.add_trace(go.Scatter(y=history.history['val_loss'], mode='lines', name='Test Loss'))
    fig_loss.update_layout(title='Model Loss', xaxis_title='Epoch', yaxis_title='Loss', template="plotly_white")
    st.plotly_chart(fig_loss, use_container_width=True)

    fig_accuracy = go.Figure()
    fig_accuracy.add_trace(go.Scatter(y=history.history['accuracy'], mode='lines', name='Train Accuracy'))
    fig_accuracy.add_trace(go.Scatter(y=history.history['val_accuracy'], mode='lines', name='Test Accuracy'))
    fig_accuracy.update_layout(title='Model Accuracy', xaxis_title='Epoch', yaxis_title='Accuracy', template="plotly_white")
    st.plotly_chart(fig_accuracy, use_container_width=True)

def train_DL(X, y, n_splits=2, epochs=10, batch_size=32, learning_rate=0.001,
             progress_bar=None, warnings_out=None, balance=None):
    le = LabelEncoder()
    y = le.fit_transform(y)  # int array
    class_names = le.classes_
    num_classes = len(class_names)

    X_arr = np.nan_to_num(np.asarray(X, dtype='float32'))
    n_features = X_arr.shape[1]
    feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'feature_{i}' for i in range(n_features)]

    builders = {'MLP': build_mlp, 'CNN': build_cnn, 'RNN': build_rnn}
    # An LSTM reads one time step per feature: thousands of m/z bins means
    # thousands of sequential steps (hours of training, no meaning for a spectrum).
    if n_features > 1000:
        _msg = (f"RNN skipped: {n_features} features is too many for an LSTM "
                "(bin the data to at most 1000 features to include it).")
        if warnings_out is not None:
            warnings_out.append(_msg)      # worker thread: no st.* call
        else:
            st.warning(_msg)
        builders.pop('RNN')

    if num_classes < 2:
        _msg = "Deep learning skipped: at least 2 classes are required."
        if warnings_out is not None:
            warnings_out.append(_msg)
        else:
            st.warning(_msg)
        return {}
    if n_features < 5 and 'CNN' in builders:     # two Conv1D(kernel=3) need >= 5 steps
        builders.pop('CNN')
        _msg = "CNN skipped: at least 5 features are required."
        if warnings_out is not None:
            warnings_out.append(_msg)
        else:
            st.warning(_msg)

    # StratifiedKFold raises when n_splits > smallest class
    _min_count = int(np.min(np.bincount(y)))
    n_splits = max(2, min(int(n_splits), _min_count))
    if _min_count >= 2:
        folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1).split(X_arr, y))
    else:
        from sklearn.model_selection import KFold
        n_splits = max(2, min(n_splits, len(y)))
        _w = "A class has a single sample: using plain K-fold (metrics are unreliable)."
        if warnings_out is not None:
            warnings_out.append(_w)
        else:
            st.warning(_w)
        folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=1).split(X_arr, y))
    results = {}

    # One progress bar for the whole run (models x folds x epochs). It used to be a new
    # bar per fold, and a bar the user could not follow when the tab was left.
    if progress_bar is None:
        if warnings_out is not None:        # worker thread: no st.* widget
            progress_bar = SimpleNamespace(progress=lambda *a, **k: None)
        else:
            progress_bar = st.progress(0)
    _total_steps = max(1, len(builders) * len(folds) * int(epochs))
    _state = {"done": 0, "label": ""}

    def _report(text=None):
        try:
            progress_bar.progress(min(_state["done"] / _total_steps, 1.0),
                                  text=text or _state["label"])
        except TypeError:                  # old Streamlit: no text argument
            progress_bar.progress(min(_state["done"] / _total_steps, 1.0))

    for model_name, build in builders.items():
        accuracy_list, f1_list = [], []
        all_y_test, all_y_pred = [], []     # reset for every model

        for fold_i, (train_idx, test_idx) in enumerate(folds):
            # Fresh model and scaler for every fold: no weights and no statistics
            # carried over from the data that is later used as test set.
            scaler = StandardScaler().fit(X_arr[train_idx])
            X_train = scaler.transform(X_arr[train_idx]).astype('float32')
            X_test = scaler.transform(X_arr[test_idx]).astype('float32')
            y_train = y[train_idx]
            if balance and str(balance).lower() != 'none':
                # rééchantillonnage uniquement sur la partie ENTRAÎNEMENT du fold
                from app.core.profiler_balance import resample_training_fold
                X_train, y_train = resample_training_fold(X_train, y_train, balance)
                X_train = np.asarray(X_train, dtype='float32')
            if model_name != 'MLP':                  # CNN / RNN expect (samples, steps, 1)
                X_train = np.expand_dims(X_train, axis=-1)
                X_test = np.expand_dims(X_test, axis=-1)
            y_test = y[test_idx]

            model = build(n_features, num_classes, learning_rate)
            _K = _keras()

            class _EpochTick(_K.Callback):
                def __init__(self, tag):
                    super().__init__()
                    self.tag = tag

                def on_epoch_end(self, epoch, logs=None):
                    _state["done"] += 1
                    _report(f"{self.tag} - epoch {epoch + 1}/{epochs}")

            _tag = f"{model_name} - fold {fold_i + 1}/{len(folds)}"
            _report(f"{_tag} - starting")
            callbacks = [_EpochTick(_tag)]
            history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                                validation_data=(X_test, y_test), callbacks=callbacks, verbose=0)

            y_pred = np.argmax(model.predict(X_test, batch_size=256, verbose=0), axis=1)
            accuracy_list.append(accuracy_score(y_test, y_pred))
            f1_list.append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            all_y_test.extend(y_test)
            all_y_pred.extend(y_pred)

        # The returned model, X_test, y_test and history are those of the LAST fold:
        # X_test was never seen by this model, so the report stays honest.
        results[model_name] = {
            'accuracy_mean': np.mean(accuracy_list),
            'accuracy_std': np.std(accuracy_list),
            'accuracy': accuracy_list[-1],
            'f1_mean': np.mean(f1_list),
            'f1_std': np.std(f1_list),
            'label_encoder': le,
            'scaler': scaler,            # needed to predict on new raw data
            'model': model,
            'X_test': X_test,
            'y_test': y_test,
            'history': history,
            'all_y_test': all_y_test,
            'all_y_pred': all_y_pred,
            'features': feature_names,
        }
    _state["done"] = _total_steps
    _report("Deep learning training complete")
    return results

def display_global_results(model_results):
    all_y_test = model_results['all_y_test']
    all_y_pred = model_results['all_y_pred']
    label_encoder = model_results['label_encoder']

    y_test_decoded = label_encoder.inverse_transform(all_y_test)
    y_pred_decoded = label_encoder.inverse_transform(all_y_pred)

    st.markdown("**k-fold Classification Report:**")
    st.text(classification_report(y_test_decoded, y_pred_decoded, zero_division=0))

    st.markdown("**k-fold Confusion Matrix:**")
    cm = confusion_matrix(y_test_decoded, y_pred_decoded, labels=label_encoder.classes_)
    fig_cm = px.imshow(
        cm, x=list(label_encoder.classes_), y=list(label_encoder.classes_),
        labels=dict(x="Predicted", y="Actual", color="Count"),
        color_continuous_scale="Blues", text_auto=True, aspect="auto",
        title="k-fold Confusion Matrix"
    )
    fig_cm.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10),
                         plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_cm, use_container_width=True)
    st.session_state["_report_dl_kfold_confusion"] = ("plotly", fig_cm)

    accuracy = accuracy_score(y_test_decoded, y_pred_decoded)
    st.markdown(f"**Global Accuracy**: {accuracy:.4f}")
