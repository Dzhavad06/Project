# Text Project


## Файлы

- `build_real_text_dataset.py` — сборка корпуса из локальных и удалённых реальных источников
- `train_bilstm_text_project.py` — обучение `BiLSTM`-модели
- `build_ilibrary_segmentation_notebook.py` — генерация ноутбука `final_project_bilstm.ipynb`
- `README_text_project.md` — краткая инструкция

## Запуск на сервере

```bash
mkdir -p ~/final_project
cd ~/final_project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements_text_project.txt
```
Для удалённых текстов используется загрузка из открытых источников:

- русскоязычная Википедия для научно-математических текстов
- Викитека для классических литературных произведений


