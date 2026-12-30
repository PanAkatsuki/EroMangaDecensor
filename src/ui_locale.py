"""Stable locale for one application session. User text is never translated."""
import json
import os
import tempfile
from pathlib import Path

import app_info
from messages import MESSAGES
from algorithm_labels import ALGORITHM_LABELS

MESSAGES.update(ALGORITHM_LABELS)

LANGUAGES = {'en': 'English', 'zh': '简体中文', 'ja': '日本語'}


def preference():
    path = app_info.data_root()/'language.json'
    if not path.exists() and not app_info.custom_data():
        path = app_info.previous_file(path.name) or path
    try:
        code = json.loads(path.read_text(encoding='utf-8'))['language']
        return code if code in LANGUAGES else 'en'
    except (OSError, ValueError, TypeError, KeyError):
        return 'en'


def save(code):
    if code not in LANGUAGES:
        raise ValueError('Unsupported language')
    root = app_info.data_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=root, encoding='utf-8', delete=False) as f:
        tmp = Path(f.name)
        json.dump({'language':code}, f)
    try:
        os.replace(tmp, root/'language.json')
    finally:
        tmp.unlink(missing_ok=True)


LANG = os.environ.get('MANGADECENSOR_LANG') or preference()
if LANG not in LANGUAGES:
    LANG = 'en'


def tr(key, *args):
    text = key if LANG == 'zh' else MESSAGES[key][int(LANG == 'ja')]
    return text.format(*args) if args else text
