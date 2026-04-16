from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# Базовые пути: где лежит датасет, куда сохраняем результаты и модель
ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "thematic_fragments.csv"
FALLBACK_DATASET_PATH = ROOT / "data" / "text_project" / "processed" / "thematic_fragments.csv"
RESULTS_DIR = ROOT / "results" / "text_project"
MODEL_DIR = ROOT / "artifacts" / "text_project"

# Создаём директории для результатов и артефактов обучения
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def resolve_dataset_path(dataset_path: Path) -> Path:
    """Найти датасет в ожидаемых местах и дать понятную ошибку, если файла нет."""
    candidates: list[Path] = [dataset_path]

    if dataset_path == DATASET_PATH:
        candidates.append(FALLBACK_DATASET_PATH)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"Dataset file was not found. Checked:\n{checked}")


def set_seed(seed: int) -> None:
    """Фиксируем все случайные генераторы для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def choose_stratify_labels(df: pd.DataFrame) -> pd.Series:
    """Выбирает метки для стратификации train/val/test.

    Если комбинаций (theme, tag) достаточно много (каждой ≥ 3 примеров),
    стратифицируем по паре theme__tag, иначе по одной теме.
    """
    combined = df["theme"].astype(str) + "__" + df["tag"].astype(str)
    if (combined.value_counts() >= 3).all():
        return combined
    return df["theme"].astype(str)


def encode_labels(values: pd.Series) -> tuple[np.ndarray, dict[str, int], dict[int, str]]:
    """Кодирует строковые метки в целые индексы и возвращает прямое/обратное отображение."""
    unique_values = sorted(values.astype(str).unique().tolist())
    forward = {label: index for index, label in enumerate(unique_values)}   # label → id
    reverse = {index: label for label, index in forward.items()}            # id → label
    encoded = values.astype(str).map(forward).to_numpy(dtype=np.int32)
    return encoded, forward, reverse


def prepare_text_sequences(
    texts: list[str],
    vocab_size: int = 20000,
    max_length: int | None = None,
) -> tuple[np.ndarray, Tokenizer, int]:
    """Токенизирует и падит тексты до фиксированной длины.

    1) Строим Tokenizer ограничиваемся vocab_size частыми токенами.
    2) Преобразуем тексты в последовательности индексов.
    3) Берём 95-й перцентиль длины как ориентир для max_length.
    4) Падим/обрезаем до max_length.
    """
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)
    inferred_length = int(np.percentile([len(seq) for seq in sequences], 95))

    # Если max_length не передан, выбираем разумное значение в диапазоне [40, 220]
    max_length = max_length or max(40, min(220, inferred_length))

    padded = pad_sequences(
        sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )
    return padded, tokenizer, max_length


def build_bilstm_model(
    vocab_size: int,
    sequence_length: int,
    num_themes: int,
    num_tags: int,
    embedding_dim: int = 128,
) -> keras.Model:
    """Строит двухвыходную модель BiLSTM для предсказания theme и tag.

    Вход: последовательность индексов токенов.
    Общий стек: Embedding → SpatialDropout → BiLSTM ×2 → Dropout → Dense.
    Выходы: два softmax-головы — по тематике и по тегу сегмента.
    """
    inputs = keras.Input(shape=(sequence_length,), name="tokens")

    # Встраивание индексов слов в плотные вектора
    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs)
    x = layers.SpatialDropout1D(0.25)(x)

    # Две двунаправленные LSTM: сначала возвращаем последовательность, затем один вектор
    x = layers.Bidirectional(layers.LSTM(96, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.35)(x)

    # Общий полносвязный слой для двух задач
    shared = layers.Dense(96, activation="relu")(x)
    shared = layers.Dropout(0.25)(shared)

    # Выход для задачи классификации по тематике (science / literature)
    theme_output = layers.Dense(num_themes, activation="softmax", name="theme_output")(shared)
    # Выход для задачи классификации по тегу сегмента (s1/s2/s3)
    tag_output = layers.Dense(num_tags, activation="softmax", name="tag_output")(shared)

    model = keras.Model(inputs=inputs, outputs=[theme_output, tag_output], name="bilstm_thematic_segmenter")

    # Для обоих выходов используем sparse_categorical_crossentropy и считаем accuracy
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "theme_output": "sparse_categorical_crossentropy",
            "tag_output": "sparse_categorical_crossentropy",
        },
        metrics={
            "theme_output": ["accuracy"],
            "tag_output": ["accuracy"],
        },
    )
    return model


def class_weight_lookup(labels: np.ndarray) -> dict[int, float]:
    """Расчитывает вес классов по формуле 'balanced' из sklearn."""
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def sample_weights(labels: np.ndarray) -> np.ndarray:
    """Формирует вектор sample_weight по меткам класса."""
    lookup = class_weight_lookup(labels)
    return np.array([lookup[int(value)] for value in labels], dtype=np.float32)


def plot_training_history(history: keras.callbacks.History) -> None:
    """Сохраняет историю обучения в CSV и рисует кривые loss/accuracy."""
    import matplotlib.pyplot as plt

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(RESULTS_DIR / "training_history.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Какие кривые рисуем: (train_metric, val_metric, заголовок)
    metrics = [
        ("loss", "val_loss", "Total loss"),
        ("theme_output_accuracy", "val_theme_output_accuracy", "Theme accuracy"),
        ("tag_output_accuracy", "val_tag_output_accuracy", "Tag accuracy"),
        ("tag_output_loss", "val_tag_output_loss", "Tag loss"),
    ]

    for axis, (train_key, valid_key, title) in zip(axes.flatten(), metrics):
        axis.plot(history.history.get(train_key, []), label="train")
        axis.plot(history.history.get(valid_key, []), label="validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], filename: str, title: str) -> None:
    """Строит матрицу ошибок (confusion matrix) и сохраняет в PNG."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def to_serializable_report(report: dict) -> dict:
    """Преобразует отчёт sklearn (classification_report) в JSON-сериализуемый вид.

    Все значения приводятся к float, вложенные словари обрабатываются рекурсивно по одному уровню.
    """
    serializable: dict = {}
    for key, value in report.items():
        if isinstance(value, dict):
            serializable[key] = {inner_key: float(inner_value) for inner_key, inner_value in value.items()}
        else:
            serializable[key] = float(value)
    return serializable


def run_training(
    dataset_path: Path = DATASET_PATH,
    epochs: int = 12,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    """Основной цикл обучения: подготовка данных, обучение, оценка и сохранение артефактов."""
    set_seed(seed)
    dataset_path = resolve_dataset_path(Path(dataset_path))

    # Загружаем датасет фрагментов и выбрасываем пустые строки
    df = pd.read_csv(dataset_path)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    # Подготовка признаков (последовательности токенов) и меток
    X_all, tokenizer, max_length = prepare_text_sequences(df["text"].tolist())
    theme_labels, theme_to_id, id_to_theme = encode_labels(df["theme"])
    tag_labels, tag_to_id, id_to_tag = encode_labels(df["tag"])

    # Стратифицированное разбиение: train / holdout (val+test)
    stratify_source = choose_stratify_labels(df)
    indices = np.arange(len(df))
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=stratify_source,
    )

    # Делим holdout пополам на валидацию и тест тоже со стратификацией
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)
    holdout_stratify = choose_stratify_labels(holdout_df)
    val_idx_rel, test_idx_rel = train_test_split(
        np.arange(len(holdout_idx)),
        test_size=0.50,
        random_state=seed,
        stratify=holdout_stratify,
    )
    val_idx = holdout_idx[val_idx_rel]
    test_idx = holdout_idx[test_idx_rel]

    # Разделяем массивы признаков и меток по индексам
    X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
    y_theme_train, y_theme_val, y_theme_test = theme_labels[train_idx], theme_labels[val_idx], theme_labels[test_idx]
    y_tag_train, y_tag_val, y_tag_test = tag_labels[train_idx], tag_labels[val_idx], tag_labels[test_idx]

    # Вокабуляр ограничиваем реальным размером word_index + 1
    vocab_size = min(20000, len(tokenizer.word_index) + 1)

    # Строим модель BiLSTM с двумя выходами
    model = build_bilstm_model(
        vocab_size=vocab_size,
        sequence_length=max_length,
        num_themes=len(theme_to_id),
        num_tags=len(tag_to_id),
    )

    # Коллбеки: ранняя остановка, уменьшение learning rate, сохранение лучшей модели
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_bilstm.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    # Обучение с раздельными sample_weight для каждой из задач (theme/tag)
    history = model.fit(
        X_train,
        [y_theme_train, y_tag_train],
        validation_data=(X_val, [y_theme_val, y_tag_val]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
        sample_weight=[
            sample_weights(y_theme_train),
            sample_weights(y_tag_train),
        ],
    )

    # Предсказания на тесте: вероятности и аргмаксы
    theme_probs, tag_probs = model.predict(X_test, batch_size=batch_size, verbose=0)
    theme_pred = theme_probs.argmax(axis=1)
    tag_pred = tag_probs.argmax(axis=1)

    # Отчёты по качеству для темы и тега
    theme_report = classification_report(
        y_theme_test,
        theme_pred,
        target_names=[id_to_theme[index] for index in range(len(id_to_theme))],
        output_dict=True,
        zero_division=0,
    )
    tag_report = classification_report(
        y_tag_test,
        tag_pred,
        target_names=[id_to_tag[index] for index in range(len(id_to_tag))],
        output_dict=True,
        zero_division=0,
    )

    # Итоговая оценка модели по встроенным метрикам Keras на тесте
    evaluation = model.evaluate(
        X_test,
        [y_theme_test, y_tag_test],
        verbose=0,
        return_dict=True,
    )

    # Метаданные эксперимента и сводные метрики
    metadata = {
        "dataset_path": str(dataset_path),
        "train_size": int(len(train_idx)),
        "validation_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "max_length": int(max_length),
        "vocab_size": int(vocab_size),
        "theme_mapping": theme_to_id,
        "tag_mapping": tag_to_id,
        "evaluation": {key: float(value) for key, value in evaluation.items()},
        "theme_report": to_serializable_report(theme_report),
        "tag_report": to_serializable_report(tag_report),
    }

    # Сохраняем JSON с метриками и отчётами
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Сохраняем токенайзер чтобы воспроизводить препроцессинг при инференсе
    (MODEL_DIR / "tokenizer.json").write_text(tokenizer.to_json(), encoding="utf-8")

    # Таблица с предсказаниями на тесте и довериями (max probability)
    prediction_frame = df.iloc[test_idx][
        ["fragment_id", "source_title", "theme", "tag", "text"]
    ].copy()
    prediction_frame["predicted_theme"] = [id_to_theme[int(value)] for value in theme_pred]
    prediction_frame["predicted_tag"] = [id_to_tag[int(value)] for value in tag_pred]
    prediction_frame["theme_confidence"] = theme_probs.max(axis=1)
    prediction_frame["tag_confidence"] = tag_probs.max(axis=1)
    prediction_frame.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # Графики обучения и матрицы ошибок
    plot_training_history(history)
    plot_confusion(
        y_theme_test,
        theme_pred,
        [id_to_theme[index] for index in range(len(id_to_theme))],
        "theme_confusion_matrix.png",
        "Theme classification",
    )
    plot_confusion(
        y_tag_test,
        tag_pred,
        [id_to_tag[index] for index in range(len(id_to_tag))],
        "tag_confusion_matrix.png",
        "Tag classification",
    )

    return metadata


def parse_args() -> argparse.Namespace:
    """Параметры командной строки для запуска обучения.

    Позволяет переопределить путь до датасета и гиперпараметры (эпохи, batch_size, seed).
    """
    parser = argparse.ArgumentParser(description="Train a Keras BiLSTM on thematic Russian text fragments.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Path to CSV dataset.")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    """Точка входа: запускает обучение и печатает краткий отчёт по метрикам."""
    args = parse_args()
    metrics = run_training(
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print("Training completed.")
    print(json.dumps(metrics["evaluation"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
