import argparse
import html
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

# Базовые пути проекта
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "text_project"
RAW_DIR = DATA_DIR / "raw"          # Сырой текст (кэш после загрузки/очистки)
PROCESSED_DIR = DATA_DIR / "processed"  # Финальные датасеты
RESULTS_DIR = ROOT / "results" / "text_project"  # Отчёты и графики

# Создаём директории, если их ещё нет
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Идентификатор для вежливого обращения к API Википедии/Викитеки
USER_AGENT = "CodexTextSegmentationBot/1.0 (educational project dataset builder)"

# HTTP-сессия с общими заголовками и таймаутами
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})
# Регулярные выражения

# Разделяем текст на предложения: ищем пробелы после [.?!…] и перед кавычками/скобками/буквами
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"«(—A-ZА-ЯЁ])")

# Ссылки в квадратных скобках, например [1], [23]
BRACKET_REF_RE = re.compile(r"\[\d+\]")

# Любые HTML-теги <...>
HTML_TAG_RE = re.compile(r"<[^>]+>")

# HTML-комментарии вида 
COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)

# Сноски <ref>...</ref> и самозакрывающиеся <ref .../>
REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", flags=re.S)

# Заголовки в вики-разметке: строки вида Заголовок 
HEADING_RE = re.compile(r"^=+\s*.*?\s*=+$", flags=re.M)
MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s*.*?$", flags=re.M)

# Таблицы в вики-разметке |
TABLE_RE = re.compile(r"\{\|.*?\|\}", flags=re.S)

# Ссылки на файлы/категории которые не несут текстового содержимого
FILE_LINK_RE = re.compile(r"\[\[(?:Файл|File|Категория|Category):[^\]]+\]\]")


# Описание источников

# Научные статьи (в основном Википедия) будут размечаться как "science"
SCIENCE_SOURCES = [
    {
        "source_id": "science_quantum",
        "author": "Русская Википедия",
        "title": "Квантовая механика",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_fem",
        "author": "Русская Википедия",
        "title": "Метод конечных элементов",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_random_process",
        "author": "Русская Википедия",
        "title": "Случайный процесс",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_riemann",
        "author": "Русская Википедия",
        "title": "Риманова геометрия",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_neural_network",
        "author": "Русская Википедия",
        "title": "Нейронная сеть",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_godel",
        "author": "Русская Википедия",
        "title": "Теоремы Гёделя о неполноте",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_probability",
        "author": "Русская Википедия",
        "title": "Теория вероятностей",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_schrodinger",
        "author": "Русская Википедия",
        "title": "Уравнение Шрёдингера",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_functional_analysis",
        "author": "Русская Википедия",
        "title": "Функциональный анализ",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
    {
        "source_id": "science_category_theory",
        "author": "Русская Википедия",
        "title": "Теория категорий",
        "theme": "science",
        "kind": "wikipedia_extract",
    },
]

# Художественная литература (Викитека), тема "literature"
LITERATURE_SOURCES = [
    {
        "source_id": "lit_tolstoy_after_ball",
        "author": "Лев Толстой",
        "title": "После бала (Толстой)",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_tolstoy_sevastopol",
        "author": "Лев Толстой",
        "title": "Севастополь в декабре месяце (Толстой)",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_pushkin_captain",
        "author": "Александр Пушкин",
        "title": "Капитанская дочка (Пушкин)/1960 (СО)/Глава I",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_chekhov_chameleon",
        "author": "Антон Чехов",
        "title": "Хамелеон (Чехов)/Версия 2",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_chekhov_dog_lady",
        "author": "Антон Чехов",
        "title": "Дама с собачкой (Чехов)/Версия 2",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_dostoevsky_white_nights",
        "author": "Фёдор Достоевский",
        "title": "Белые ночи (Достоевский)/1988 (СО)",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
    {
        "source_id": "lit_dostoevsky_notes",
        "author": "Фёдор Достоевский",
        "title": "Записки из подполья (Достоевский)/Часть 2/Глава 1",
        "theme": "literature",
        "kind": "wikisource_raw",
    },
]

# Путь до локального размеченного датасета (Булгаков)
DEFAULT_LOCAL_TAGGED_DATASET = ROOT / "bulgakov_dataset_full.csv"

# Маркеры указывающие на 1-е лицо (я/мы и формы)
FIRST_PERSON_MARKERS = {
    "я",
    "меня",
    "мне",
    "мной",
    "мой",
    "моя",
    "моё",
    "мои",
    "мы",
    "нас",
    "нам",
    "нами",
}

# Слова/обороты характерные для внутреннего монолога и размышлений
INNER_MONOLOGUE_MARKERS = {
    "думал",
    "думала",
    "подумал",
    "подумала",
    "вспомнил",
    "вспомнила",
    "чувствовал",
    "чувствовала",
    "казалось",
    "почудилось",
    "неужели",
    "зачем",
    "почему",
    "отчего",
    "как же",
    "что же",
    "разве",
    "неужто",
}


@dataclass
class FragmentRecord:
    """Один фрагмент текста в итоговом датасете."""
    fragment_id: str      # Уникальный ID фрагмента (source_id + порядковый номер)
    source_id: str        # Идентификатор источника 
    source_title: str     # Заголовок статьи/произведения
    author: str           # Автор или Википедия
    theme: str            # Тематика: "science" или "literature"
    tag: str              # Метка сегмента: s1/s2/s3
    text: str             # Исходный текст фрагмента
    tagged_text: str      # Текст обёрнутый в <sX>...</sX>
    tag_source: str       # Правило/источник по которому был назначен tag
    source_kind: str      # Тип источника: wikipedia_extract / wikisource_raw / local_csv
    source_url: str       # URL или путь до файла
    char_length: int      # Длина фрагмента в символах
    word_length: int      # Длина фрагмента в словах



# Загрузка исходных текстов
def fetch_wikipedia_extract(title: str) -> tuple[str, str]:
    """Получить текст статьи из русской Википедии через API extracts.

    Возвращает:
        (plain_text, url_запроса)
    """
    api = "https://ru.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "explaintext": 1,
        "format": "json",
        "formatversion": 2,
        "utf8": 1,
    }
    response = SESSION.get(api, params=params, timeout=30)
    response.raise_for_status()
    page = response.json().get("query", {}).get("pages", [{}])[0]
    return page.get("extract", ""), str(response.url)


def fetch_wikisource_raw(title: str) -> tuple[str, str]:
    """Получить сырой вики-текст произведения из Викитеки.

    Используется action=raw, чтобы получить оригинальную вики-разметку.
    """
    url = "https://ru.wikisource.org/w/index.php"
    response = SESSION.get(url, params={"title": title, "action": "raw"}, timeout=30)
    response.raise_for_status()
    return response.text, str(response.url)


def cache_text(source_id: str, text: str) -> None:
    """Сохранить промежуточный очищенный текст в RAW_DIR для кэширования/отладки."""
    (RAW_DIR / f"{source_id}.txt").write_text(text, encoding="utf-8")



# Очистка текста

def clean_wikipedia_text(text: str) -> str:
    """Очистить plain-text из Википедии: убрать служебные разделы и лишние переносы."""
    text = html.unescape(text)
    text = text.replace("\r", "")
    text = BRACKET_REF_RE.sub("", text)
    text = HEADING_RE.sub(" ", text)
    text = MARKDOWN_HEADING_RE.sub(" ", text)

    stop_match = re.search(
        r"(?im)^\s*(?:==+\s*)?(см\.\s*также|примечания|литература|ссылки|источники)(?:\s*==+)?\s*$",
        text,
    )
    if stop_match:
        text = text[: stop_match.start()]

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_nested_templates(text: str) -> str:
    """Удалить вложенные шаблоны из вики-разметки.

    Делаем несколько проходов, пока текст не перестаёт меняться.
    """
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    return text


def clean_wikisource_raw(text: str) -> str:
    """Очистить вики-разметку Викитеки до обычного текста.

    Удаляются комментарии, шаблоны, таблицы, технические теги и служебные строки.
    """
    text = text.replace("\r", "")
    text = COMMENT_RE.sub(" ", text)
    text = REF_RE.sub(" ", text)
    text = TABLE_RE.sub(" ", text)
    text = FILE_LINK_RE.sub(" ", text)
    text = strip_nested_templates(text)
    text = re.sub(r"<pages[^>]+/>", " ", text)
    # Стихи переносим в отдельные строки
    text = re.sub(r"<poem[^>]*>|</poem>", "\n", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = HEADING_RE.sub(" ", text)
    text = MARKDOWN_HEADING_RE.sub(" ", text)

    # Вики-ссылки 
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)

    # Убираем выделения '''жирный'''/''курсив''
    text = text.replace("'''", "").replace("''", "")

    text = html.unescape(text)
    text = text.replace("&nbsp;", " ")
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"__[A-ZА-ЯЁ_]+__", " ", text)

    # Убираем строки с техническими категориями/директивами
    text = re.sub(r"(?m)^\s*(?:Категория|DEFAULTSORT|__NOTOC__|__TOC__).*?$", " ", text)
    text = re.sub(r"(?m)^\s*Источник:.*?$", " ", text)
    text = re.sub(r"(?m)^\s*\*.*?$", " ", text)

    stop_match = re.search(
        r"(?im)^\s*(?:==+\s*)?(примечания|ссылки|литература)(?:\s*==+)?\s*$",
        text,
    )
    if stop_match:
        text = text[: stop_match.start()]

    # Сжимаем длинные блоки пустых строк
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_local_text(text: str) -> str:
    """Очистка текста из локального CSV (с уже размеченными тегами s1/s2/s3)."""
    # Убираем старые XML-подобные теги сегментов
    text = re.sub(r"</?s[123]>", " ", text)
    text = BRACKET_REF_RE.sub("", text)
    text = text.replace("\r", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_text(text: str) -> str:
    """Нормализация пробелов и переводов строк для дальнейшей сегментации."""
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    # Сжимаем последовательности пробелов/табов
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Фильтрация и сегментация

def is_content_paragraph(paragraph: str) -> bool:
    stripped = paragraph.strip()

    # Совсем короткие куски игнорируем
    if len(stripped) < 60:
        return False

    if stripped.startswith("{\\displaystyle") or stripped.startswith("{\\textstyle"):
        return False

    if stripped.startswith("http://") or stripped.startswith("https://"):
        return False

    if re.match(r"^(?:==+|#+)", stripped):
        return False

    # Строки ВВЕРХНЕМ РЕГИСТРЕ с малым числом слов часто являются заголовками
    if stripped.upper() == stripped and len(stripped.split()) < 8:
        return False

    # Краткая строка 'Глава X' — тоже заголовок, а не текст
    if stripped.startswith("Глава ") and len(stripped.split()) < 8:
        return False

    # Игнорируем заголовок "Белая гвардия" из локального датасета
    if stripped.startswith("Белая гвардия"):
        return False

    bad_markers = (
        "ISBN",
        "Архивировано",
        "Wayback Machine",
        "Дата обращения",
        "YouTube",
        "doi",
        "Издательство",
        "Категория:",
    )
    if any(marker.lower() in stripped.lower() for marker in bad_markers):
        return False

    if re.search(r"\b(?:http|www\.|be:|en:|fr:|de:)\S*", stripped, flags=re.I):
        return False

    cyrillic_letters = len(re.findall(r"[А-Яа-яЁё]", stripped))
    if cyrillic_letters < max(25, int(len(stripped) * 0.35)):
        return False

    if len(re.findall(r"[=\\_{}<>]", stripped)) > 6:
        return False

    if len(re.findall(r"\d", stripped)) > max(12, len(stripped) // 8):
        return False

    if stripped.count("—") > 3 and len(re.findall(r"\d{4}", stripped)) >= 2:
        return False

    if len(re.findall(r"\b[А-ЯЁ]\.\s*[А-ЯЁ]\.", stripped)) >= 3:
        return False

    return True


def sentence_chunks(paragraph: str, min_chars: int = 160, max_chars: int = 520) -> list[str]:
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(paragraph) if part.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        # Случай сверхдлинного предложения: разбиваем по запятым/двоеточиям
        if len(sentence) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""

            parts = re.split(r"(?<=[,;:])\s+", sentence)
            buffer = ""
            for part in parts:
                if len(buffer) + len(part) + 1 <= max_chars:
                    buffer = f"{buffer} {part}".strip()
                else:
                    if buffer:
                        chunks.append(buffer.strip())
                    buffer = part
            if buffer:
                chunks.append(buffer.strip())
            continue

        # Наращиваем текущий фрагмент пока не выйдем за max_chars
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars or len(current) < min_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    # Короткие хвосты приклеиваем к предыдущему фрагменту
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < min_chars * 0.6:
            merged[-1] = f"{merged[-1]} {chunk}".strip()
        else:
            merged.append(chunk)

    return merged


def guess_segment_tag(text: str, theme: str) -> tuple[str, str]:
    normalized = " ".join(text.lower().split())

    # Научные статьи целиком считаем экспозиционным текстом
    if theme == "science":
        return "s1", "rule_science_expository"

    # Признаки прямой речи: тире в начале реплики или кавычки «»
    if re.search(r"(^|[\n ])[-—]\s*[а-яёa-z]", text.lower()) or "«" in text or "»" in text:
        return "s3", "rule_direct_speech"

    score = 0
    words = set(re.findall(r"[а-яё]+", normalized))

    # Наличие 1-го лица добавляет балл
    if words & FIRST_PERSON_MARKERS:
        score += 2

    # Слова-маркеры внутреннего монолога добавляют 2 балла
    if any(marker in normalized for marker in INNER_MONOLOGUE_MARKERS):
        score += 2

    if any(marker in normalized for marker in ("чувств", "хотел", "желал", "боял", "казал", "вспомин", "мечтал", "одинок")):
        score += 1

    # Вопросительные и многоточия усиливают «внутренность»
    if "?" in text or "..." in text:
        score += 1

    if score >= 2:
        return "s2", "rule_inner_monologue"

    return "s1", "rule_narrative"


def wrap_tag(text: str, tag: str) -> str:
    """Оборачивает текст фрагмента в XML-подобный тег <sX>...</sX>."""
    return f"<{tag}>{text}</{tag}>"



# Построение фрагментов

def build_fragments_from_text(
    source_id: str,
    source_title: str,
    author: str,
    theme: str,
    source_kind: str,
    source_url: str,
    text: str,
) -> list[FragmentRecord]:
    """Разбить очищенный текст источника на фрагменты и размечать их тегами.

    1) Нормализуем текст и режем по двойным переводам строк на параграфы.
    2) Отфильтровываем служебные/заголовочные параграфы.
    3) Каждый параграф дробим на sentence_chunks.
    4) Применяем guess_segment_tag и формируем FragmentRecord.
    """
    normalized = normalize_text(text)
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", normalized) if is_content_paragraph(part)]

    records: list[FragmentRecord] = []
    counter = 1

    for paragraph in paragraphs:
        for chunk in sentence_chunks(paragraph):
            tag, tag_source = guess_segment_tag(chunk, theme)
            fragment_id = f"{source_id}_{counter:04d}"

            records.append(
                FragmentRecord(
                    fragment_id=fragment_id,
                    source_id=source_id,
                    source_title=source_title,
                    author=author,
                    theme=theme,
                    tag=tag,
                    text=chunk,
                    tagged_text=wrap_tag(chunk, tag),
                    tag_source=tag_source,
                    source_kind=source_kind,
                    source_url=source_url,
                    char_length=len(chunk),
                    word_length=len(chunk.split()),
                )
            )
            counter += 1

    return records


# Локальный уже размеченный датасет

def load_existing_tagged_dataset(dataset_path: Optional[Path] = None) -> list[FragmentRecord]:
    """Загрузить локальный CSV с уже размеченными фрагментами Булгакова."""
    dataset_path = dataset_path or DEFAULT_LOCAL_TAGGED_DATASET
    if not dataset_path.exists():
        return []

    df = pd.read_csv(dataset_path)

    # Приводим текст к единому виду и выбрасываем совсем мелкие куски
    df["text"] = df["text"].astype(str).map(lambda value: normalize_text(clean_local_text(value)))
    df = df[df["text"].str.len() >= 40].copy()

    records: list[FragmentRecord] = []
    for index, row in enumerate(df.itertuples(index=False), start=1):
        tag = getattr(row, "tag")
        text = getattr(row, "text")
        fragment_id = f"bulgakov_existing_{index:04d}"

        records.append(
            FragmentRecord(
                fragment_id=fragment_id,
                source_id="lit_bulgakov_white_guard_existing",
                source_title="Белая гвардия",
                author="Михаил Булгаков",
                theme="literature",
                tag=tag,
                text=text,
                tagged_text=wrap_tag(text, tag),
                tag_source="existing_dataset",
                source_kind="local_csv",
                source_url=str(dataset_path),
                char_length=len(text),
                word_length=len(text.split()),
            )
        )

    return records


# Сборка фрагментов из одного источника

def collect_source_records(source: dict) -> list[FragmentRecord]:
    """Загрузить, очистить и разбить на фрагменты один внешний источник."""
    if source["kind"] == "wikipedia_extract":
        raw_text, source_url = fetch_wikipedia_extract(source["title"])
        cleaned = clean_wikipedia_text(raw_text)
    elif source["kind"] == "wikisource_raw":
        raw_text, source_url = fetch_wikisource_raw(source["title"])
        cleaned = clean_wikisource_raw(raw_text)
    else:
        raise ValueError(f"Unsupported source kind: {source['kind']}")

    cache_text(source["source_id"], cleaned)
    return build_fragments_from_text(
        source_id=source["source_id"],
        source_title=source["title"],
        author=source["author"],
        theme=source["theme"],
        source_kind=source["kind"],
        source_url=source_url,
        text=cleaned,
    )


def dataframe_from_records(records: Iterable[FragmentRecord]) -> pd.DataFrame:
    """Преобразовать список FragmentRecord в pandas.DataFrame для дальнейшей обработки."""
    return pd.DataFrame([record.__dict__ for record in records])


# Балансировка датасета

def rebalance_dataset(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Ограничить вклад булгаковского датасета по каждому тегу до заданного порога.

    Это нужно, чтобы один источник не доминировал над остальными.
    """
    dominant = df[df["source_id"] == "lit_bulgakov_white_guard_existing"].copy()
    others = df[df["source_id"] != "lit_bulgakov_white_guard_existing"].copy()

    if dominant.empty:
        return df

    # Верхние границы по тегам для булгаковских фрагментов
    caps = {"s1": 360, "s2": 175, "s3": 360}
    sampled_frames = []

    for tag, group in dominant.groupby("tag", observed=False):
        cap = caps.get(str(tag), len(group))
        sampled_frames.append(group.sample(n=min(len(group), cap), random_state=random_state))

    dominant_sampled = pd.concat(sampled_frames, ignore_index=True)
    balanced = pd.concat([others, dominant_sampled], ignore_index=True)
    return balanced.reset_index(drop=True)


# Отчёты и визуализация

def write_dataset_report(df: pd.DataFrame) -> None:
    """Сохранить краткую статистику датасета в JSON и Markdown-превью."""
    summary = {
        "rows": int(len(df)),
        "theme_distribution": df["theme"].value_counts().to_dict(),
        "tag_distribution": df["tag"].value_counts().to_dict(),
        "source_distribution": df["source_id"].value_counts().to_dict(),
        "avg_chars": round(float(df["char_length"].mean()), 2),
        "avg_words": round(float(df["word_length"].mean()), 2),
    }

    # JSON со сводной статистикой
    (RESULTS_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Небольшой предпросмотр первых 25 фрагментов в markdown
    preview = df[
        [
            "fragment_id",
            "source_title",
            "theme",
            "tag",
            "tag_source",
            "text",
        ]
    ].head(25)

    preview_lines = ["# Dataset Preview", ""]
    for row in preview.itertuples(index=False):
        preview_lines.append(
            f"- `{row.fragment_id}` | `{row.source_title}` | `{row.theme}` | `{row.tag}` | `{row.tag_source}`"
        )
        preview_lines.append(f"  {row.text}")
        preview_lines.append("")

    (RESULTS_DIR / "dataset_preview.md").write_text("\n".join(preview_lines), encoding="utf-8")


def maybe_save_plot(df: pd.DataFrame) -> None:
    """Если доступны matplotlib и seaborn, сохранить PNG с обзорной статистикой."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        # В среде без этих библиотек просто тихо ничего не рисуем
        return

    # Стараемся использовать стиль seaborn, если он доступен
    plt.style.use("seaborn-v0_8" if "seaborn-v0_8" in plt.style.available else "ggplot")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Распределение по тематике
    sns.countplot(data=df, x="theme", ax=axes[0], palette="Set2")
    axes[0].set_title("Theme distribution")
    axes[0].set_xlabel("Theme")
    axes[0].set_ylabel("Fragments")

    # Распределение по тегам s1/s2/s3
    sns.countplot(data=df, x="tag", order=["s1", "s2", "s3"], ax=axes[1], palette="Set1")
    axes[1].set_title("Tag distribution")
    axes[1].set_xlabel("Tag")
    axes[1].set_ylabel("Fragments")

    # Гистограмма длины фрагментов в символах
    sns.histplot(df["char_length"], bins=30, ax=axes[2], color="#4c72b0")
    axes[2].set_title("Fragment length in characters")
    axes[2].set_xlabel("Characters")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "dataset_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)




# Высокоуровневая сборка датасета

def build_dataset(
    include_remote: bool = True,
    include_local_bulgakov: bool = False,
    local_tagged_dataset: Optional[Path] = None,
) -> pd.DataFrame:
    """Собрать полный датасет тематических фрагментов.

    Параметры:
        include_remote: подтягивать ли удалённые источники (Вики/Викитека).
        include_local_bulgakov: включать ли локальный размеченный CSV Булгакова.
        local_tagged_dataset: путь к локальному CSV, если он не стандартный.
    """
    all_records: list[FragmentRecord] = []

    # Добавляем локальный уже размеченный датасет, если разрешено
    if include_local_bulgakov:
        all_records.extend(load_existing_tagged_dataset(local_tagged_dataset))

    # Добавляем фрагменты из онлайн-источников
    if include_remote:
        for source in SCIENCE_SOURCES + LITERATURE_SOURCES:
            all_records.extend(collect_source_records(source))

    if not all_records:
        raise RuntimeError("Dataset is empty. Add local data or enable remote collection.")

    # В DataFrame → удаление дублей → ребалансировка
    df = dataframe_from_records(all_records)
    df = df.drop_duplicates(subset=["theme", "tag", "text"]).reset_index(drop=True)
    df = rebalance_dataset(df)

    # Категориальные поля для удобной сортировки и подсчёта
    df["theme"] = pd.Categorical(df["theme"], categories=["science", "literature"])
    df["tag"] = pd.Categorical(df["tag"], categories=["s1", "s2", "s3"])

    df = df.sort_values(["theme", "source_id", "fragment_id"]).reset_index(drop=True)
    return df


# CLI
def parse_args() -> argparse.Namespace:
    """Разобрать аргументы командной строки для настройки сборки датасета."""
    parser = argparse.ArgumentParser(
        description="Build a real-text dataset for thematic segmentation and classification."
    )

    parser.add_argument(
        "--skip-remote",
        action="store_true",
        help="Use only the existing local tagged dataset if available.",
    )
    parser.add_argument(
        "--include-local-bulgakov",
        action="store_true",
        help="Include local bulgakov_dataset_full.csv if it exists in the workspace.",
    )
    parser.add_argument(
        "--local-tagged-dataset",
        type=Path,
        default=DEFAULT_LOCAL_TAGGED_DATASET,
        help="Path to a local pre-tagged CSV dataset.",
    )

    return parser.parse_args()


def main() -> None:
    """Точка входа скрипта: собрать датасет, сохранить его и вывести статистику."""
    args = parse_args()

    dataset = build_dataset(
        include_remote=not args.skip_remote,
        include_local_bulgakov=args.include_local_bulgakov,
        local_tagged_dataset=args.local_tagged_dataset,
    )

    # Пути до выходных файлов
    output_csv = PROCESSED_DIR / "thematic_fragments.csv"
    output_json = PROCESSED_DIR / "thematic_fragments.json"
    tagged_output = PROCESSED_DIR / "thematic_fragments_tagged.txt"
    root_output_csv = ROOT / "thematic_fragments.csv"
    root_output_json = ROOT / "thematic_fragments.json"
    root_tagged_output = ROOT / "thematic_fragments_tagged.txt"

    # CSV с метаданными и тегами
    dataset.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # JSON со списком объектов
    dataset.to_json(output_json, orient="records", force_ascii=False, indent=2)
    dataset.to_json(root_output_json, orient="records", force_ascii=False, indent=2)

    # Простой текстовый файл с подряд идущими <sX>фрагментами</sX>
    tagged_output.write_text("\n\n".join(dataset["tagged_text"].tolist()), encoding="utf-8")
    root_tagged_output.write_text("\n\n".join(dataset["tagged_text"].tolist()), encoding="utf-8")

    # Совместимость с проверками в корне проекта
    dataset.to_csv(root_output_csv, index=False, encoding="utf-8-sig")

    # Статистический отчёт и (опционально) графики
    write_dataset_report(dataset)
    maybe_save_plot(dataset)

    # Вывод краткой сводки в консоль
    source_counter = Counter(dataset["source_id"])
    print(f"Saved dataset to: {output_csv}")
    print(f"Rows: {len(dataset)}")
    print(f"Themes: {dataset['theme'].value_counts().to_dict()}")
    print(f"Tags: {dataset['tag'].value_counts().to_dict()}")
    print(f"Top sources: {dict(source_counter.most_common(5))}")


if __name__ == "__main__":
    main()
