"""Offline language selection, stable English paths and previous batch compatibility."""
import os
from pathlib import Path
import json
import shutil
import string
import subprocess
import sys
import tempfile
from unittest.mock import patch


def exercise(folder, code):
    import tkinter as tk
    import annotations
    import clean_beta as api
    import clean_batch as cb
    import ui_locale as ui
    from messages import MESSAGES
    from test_small_tone import fixture

    assert ui.LANG == code
    assert ui.tr('打开漫画') == {'en':'Open book', 'zh':'打开漫画', 'ja':'作品を開く'}[code]
    fields = lambda s: sorted(v for _,v,_,_ in string.Formatter().parse(s) if v is not None)
    for key,(en,ja) in MESSAGES.items():
        assert en and ja and fields(key)==fields(en)==fields(ja),key
        assert not any('\u3400'<=c<='\u9fff' for c in en),en

    root=tk.Tk()
    root.attributes('-alpha',0.)
    ed=api.Editor(root)
    root.geometry('880x580')
    root.update()
    assert [ed.language_menu.entrycget(i,'label') for i in range(3)]==list(ui.LANGUAGES.values())
    for button in [ed.language_button, ed.help_button, *(ed.buttons[key] for key in ('book','open','export','batch','import','duplicate','prev_page','next_page'))]:
        assert button.winfo_ismapped() and button.winfo_width()+1>=button.winfo_reqwidth(),button['text']
    next_code={'en':'zh','zh':'ja','ja':'en'}[code]
    ed.busy=True
    with patch('language_menu.messagebox.showinfo') as info, patch('language_menu.restart') as restart:
        ed.language_menu.invoke(list(ui.LANGUAGES).index(next_code))
        assert ui.preference()==next_code and info.called and not restart.called
    ed.busy=False
    with patch('language_menu.restart') as restart:
        ed.language_menu.invoke(list(ui.LANGUAGES).index(next_code))
        restart.assert_called_once_with(ed)

    source=folder/code/'作品'
    source.mkdir(parents=True)
    im,box,*_=fixture()
    src=source/'第01頁.png'
    im.save(src)
    marks={src.name:annotations.snapshot(api,im,(box,),(),cb.digest(src))}
    job=cb.Batch.create(source, marks=marks, fmt='png')
    assert job.root.name=='作品_EroMangaDecensor'
    job.run(api)
    assert job.pages[0]['status'] in cb.DONE
    assert job.input_entry(0)[0].is_file()
    paths=job.paths(0)
    assert all(p.is_file() for p in paths.values())
    assert paths['clean.png'].name==src.name
    job.manual(api,0,im,(box,))
    assert all((job.root/name).exists() for name in cb.ENGLISH)
    assert not any((job.root/name).exists() for name in cb.LEGACY)
    src_hash=cb.digest(paths['clean.png'])
    # Reconstruct only a synthetic pre-release batch, keeping its original layout.
    old=folder/code/'Legacy'
    old.mkdir()
    doc=json.loads((job.root/'batch.json').read_text('utf8'))
    del doc['output_layout']
    (old/'batch.json').write_text(json.dumps(doc),encoding='utf8')
    for english,legacy in zip(cb.ENGLISH,cb.LEGACY):
        p=job.root/english
        if p.is_dir():
            shutil.copytree(p,old/legacy)
        else:
            shutil.copy2(p,old/legacy)
    loaded=cb.Batch.load(old)
    assert loaded.layout==cb.LEGACY and loaded.input_entry(0)[0].is_file()
    assert cb.digest(loaded.paths(0)['clean.png'])==src_hash
    previous,issues=annotations.load_book(api,source,[src.name],old)
    assert not issues and src.name in previous
    loaded.manual(api,0,im,(box,))
    assert not any((old/name).exists() for name in cb.ENGLISH)
    for dest in (old,job.root):
        try:cb.files_in(dest,False)
        except ValueError:pass
        else:raise AssertionError(dest)
    print(code,src_hash,flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        env=dict(os.environ,LOCALAPPDATA=tmp,MANGADECENSOR_PREFS_DIR=str(base/'prefs'),PYTHONUTF8='1')
        env.pop('MANGADECENSOR_LANG',None)
        hashes=[]
        for code in ('en','zh','ja'):
            result=subprocess.check_output([sys.executable,__file__,tmp,code],env=env,timeout=80)
            hashes.append(result.decode('utf8').strip().split()[-1])
        assert len(set(hashes))==1
        print('English default, Chinese and Japanese, settings, English paths, legacy batch, pixel parity OK')


if __name__=='__main__':
    if len(sys.argv)>1:
        exercise(Path(sys.argv[1]),sys.argv[2])
    else:
        main()
