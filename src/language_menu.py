"""Restart only after the normal draft and active-task checks succeed."""
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox

import ui_locale as ui

# Shown in the target language so users can always find their way back.
QUESTIONS = {
    'en': 'Restart in English now? The current draft will be saved. Undo history will be cleared. Choose No to switch on next launch.',
    'zh': '现在重启并切换为简体中文吗？当前草稿将保存，撤销历史将清空。选择“否”则下次启动生效。',
    'ja': '今すぐ再起動し日本語に切り替えますか？下書きを保存し、元に戻す履歴は消去します。「いいえ」で次回起動時に反映します。',
}
LATER = {'en':'English will apply on next launch.', 'zh':'下次启动时将使用简体中文。', 'ja':'次回起動時に日本語になります。'}


def restart(editor):
    env = os.environ.copy()
    env.pop('MANGADECENSOR_LANG', None)
    command = [sys.executable]
    if getattr(sys, 'frozen', False):
        env['PYINSTALLER_RESET_ENVIRONMENT'] = '1'
    else:
        command.append(str(Path(__file__).with_name('EroMangaDecensor.py')))
    # Do not replay command line operations such as import, scan or export.
    if editor.path and Path(editor.path).is_file() and not editor.batch_page:
        command.append(str(Path(editor.path).resolve()))
    subprocess.Popen(command, env=env, close_fds=True)


def choose(editor, code):
    try:
        ui.save(code)
    except OSError as exc:
        messagebox.showerror(ui.LANGUAGES[code], str(exc), parent=editor.root)
        return
    if code == ui.LANG:
        return
    batch = editor.batch_window
    if editor.busy or editor.live_job or (batch and (batch.running or batch.importing)):
        messagebox.showinfo(ui.LANGUAGES[code], LATER[code], parent=editor.root)
        return
    if (editor.im is not None or batch) and not messagebox.askyesno(
            ui.LANGUAGES[code], QUESTIONS[code], parent=editor.root):
        return
    editor.close(restart=True)


def add(editor, header, font):
    short = {'en':'EN', 'zh':'中文', 'ja':'日本語'}
    b = tk.Menubutton(header, text=short[ui.LANG]+' ▾', font=(font,-13,'bold'),
                      bg='#203543', fg='#79e4ce', activebackground='#2a4758',
                      activeforeground='white', cursor='hand2', bd=0,
                      padx=6, pady=5, relief='flat', takefocus=True)
    menu = tk.Menu(b, tearoff=False, font=(font,-14), bg='#19232e', fg='white',
                   activebackground='#325361', activeforeground='#79e4ce')
    b.language = tk.StringVar(header, value=ui.LANG)
    for code, label in ui.LANGUAGES.items():
        menu.add_radiobutton(label=label, value=code, variable=b.language,
                             command=lambda k=code: choose(editor,k))
    b.configure(menu=menu)
    b.pack(side='left', padx=(0,3))
    editor.language_button = b
    editor.language_menu = menu
