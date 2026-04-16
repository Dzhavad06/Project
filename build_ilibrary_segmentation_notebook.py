from __future__ import annotations # Позволяет использовать типы данных, которые будут объявлены позже

import json # Импортируем модуль для работы с форматом JSON (структура .ipynb файлов)
from pathlib import Path # Импортируем Path для удобной работы с путями в файловой системе


# Определяем корневую папку проекта 
ROOT = Path(__file__).resolve().parent 
# Формируем путь, по которому будет сохранен итоговый файл блокнота
NOTEBOOK_PATH = ROOT / "final_project_bilstm.ipynb"


def markdown_cell(text: str) -> dict: # Функция для создания текстовой (Markdown) ячейки
    return {
        "cell_type": "markdown", # Указываем тип ячейки разметка
        "metadata": {}, # Метаданные ячейки (пустые)
        "source": text.splitlines(keepends=True), # Разбиваем текст на строки для формата JSON
    }


def code_cell(code: str) -> dict: # Функция для создания ячейки с программным кодом
    return {
        "cell_type": "code", # Указываем тип ячейки — код
        "execution_count": None, # Порядковый номер выполнения (пусто для нового файла)
        "metadata": {}, # Метаданные ячейки
        "outputs": [], # Список вывода после выполнения изначально пуст
        "source": code.splitlines(keepends=True), # Разбиваем строки кода
    }
def build_notebook() -> dict: # Основная функция сборки структуры всего блокнота
    cells = [ # Начинаем список ячеек, которые будут внутри файла
        markdown_cell(
            "# Система сегментации и классификации русскоязычных текстов\n\n"
            "Проект выполнен на реальных русскоязычных источниках..."
        ),
        markdown_cell(
            "## Структура проекта\n\n"
            "- build_real_text_dataset.py — сборка данных.\n"
            "- train_bilstm_text_project.py — обучение BiLSTM.\n"
        ),
        code_cell( # Добавляем ячейку с импортами внутри будущего блокнота
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from build_real_text_dataset import build_dataset\n"
            "from train_bilstm_text_project import run_training\n"
            "ROOT = Path.cwd()\n"
            "ROOT"
        ),
        markdown_cell("## 1. Сборка датасета"),
        code_cell( # Ячейка кода для инициализации сборки данных
            "dataset = build_dataset(include_remote=True, include_local_bulgakov=False)\n"
            "dataset.head()"
        ),
        markdown_cell("## 2. Сохранение корпуса"),
        code_cell( # Код для сохранения данных в форматы CSV и JSON
            "output_dir = ROOT / 'data' / 'text_project' / 'processed'\n"
            "output_dir.mkdir(parents=True, exist_ok=True)\n"
            "dataset.to_csv(output_dir / 'thematic_fragments.csv', index=False)\n"
            "print(output_dir / 'thematic_fragments.csv')"
        ),
        markdown_cell("## 3. Обучение BiLSTM"),
        code_cell( # Код запуска функции обучения модели
            "metrics = run_training(dataset_path=output_dir / 'thematic_fragments.csv', epochs=12)\n"
            "metrics['evaluation']"
        ),
    ]
    return { # Возвращаем финальный словарь соответствующий спецификации Jupyter Notebook
        "cells": cells,
        "metadata": { # Системная информация о языке и ядре
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, # Версия формата блокнота
        "nbformat_minor": 5,
    }

def main() -> None: # Главная функция управления скриптом
    notebook = build_notebook() # Генерируем структуру блокнота
    # Записываем словарь в файл, сериализуя его в JSON-строку
    NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Notebook saved to: {NOTEBOOK_PATH}") # Сообщаем об успешном сохранении

if __name__ == "__main__": # Точка входа в скрипт
    main() # Запуск основной логики
