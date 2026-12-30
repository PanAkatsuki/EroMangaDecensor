"""用临时数据库检查历史项目迁移，不触碰本机标注。"""
import os, tempfile
from pathlib import Path
from unittest.mock import patch
import bookstore
from clean_batch import digest


def db(base):
    with patch.dict(os.environ,LOCALAPPDATA=str(base)):
        os.environ.pop('MANGADECENSOR_PREFS_DIR',None)
        root=base/'Decensor175'
        paths=[]
        for folder,mode in (('2.1-Test','screen'),('2.2-Test','flat'),('2.2.1-Test','smart'),('2.3.0','adaptive22'),('2.4-Test','adaptive24'),('2.5-Test','adaptive25'),('2.6-Test','adaptive26')):
            old=bookstore.Catalog(root/folder/'library.sqlite3')
            old.create(base,folder,settings={'surface':mode})
            paths.append(old.path)
        release=bookstore.Catalog(base/'MangaDecensor'/'library.sqlite3')
        release.create(base,'v1.0',settings={'surface':'adaptive26'})
        paths.append(release.path)
        older=bookstore.Catalog(base/'MangaDecensor'/'Test-1.21'/'library.sqlite3')
        older.create(base,'v1.21',settings={'surface':'adaptive_paper'})
        paths.append(older.path)
        prior22=bookstore.Catalog(base/'MangaDecensor'/'Test-1.22'/'library.sqlite3')
        prior22.create(base,'v1.22',settings={'surface':'adaptive_paper'})
        paths.append(prior22.path)
        prior23=bookstore.Catalog(base/'MangaDecensor'/'Test-1.23'/'library.sqlite3')
        prior23.create(base,'v1.23',settings={'surface':'adaptive_paper'})
        paths.append(prior23.path)
        prior24=bookstore.Catalog(base/'MangaDecensor'/'Test-1.24'/'library.sqlite3')
        prior24.create(base,'v1.24',settings={'surface':'adaptive_paper'})
        paths.append(prior24.path)
        previous=bookstore.Catalog(base/'MangaDecensor'/'Test-1.1'/'library.sqlite3')
        previous.create(base,'v1.1',settings={'surface':'adaptive_phase'})
        paths.append(previous.path)
        full=bookstore.Catalog(base/'MangaDecensor'/'Test-1.2'/'library.sqlite3')
        full.create(base,'v1.2',settings={'surface':'adaptive_continuous'})
        paths.append(full.path)
        lite=bookstore.Catalog(base/'MangaDecensor'/'Test-1.3'/'library.sqlite3')
        lite.create(base,'v1.3',settings={'surface':'adaptive_lite'})
        paths.append(lite.path)
        paper=bookstore.Catalog(base/'MangaDecensor'/'Test-1.4'/'library.sqlite3')
        paper.create(base,'v1.4',settings={'surface':'adaptive_white'})
        paths.append(paper.path)
        rim=bookstore.Catalog(base/'MangaDecensor'/'Test-1.5'/'library.sqlite3')
        rim.create(base,'v1.5',settings={'surface':'adaptive_rim'})
        paths.append(rim.path)
        phase=bookstore.Catalog(base/'MangaDecensor'/'Test-1.6'/'library.sqlite3')
        phase.create(base,'v1.6',settings={'surface':'adaptive_phase_rim'})
        paths.append(phase.path)
        latest=bookstore.Catalog(base/'MangaDecensor'/'Test-1.7'/'library.sqlite3')
        latest.create(base,'v1.7',settings={'surface':'adaptive_paper'})
        paths.append(latest.path)
        experiment=bookstore.Catalog(base/'MangaDecensor'/'Test-1.8'/'library.sqlite3')
        experiment.create(base,'v1.8',settings={'surface':'flat'})
        paths.append(experiment.path)
        prior=bookstore.Catalog(base/'MangaDecensor'/'Test-1.14'/'library.sqlite3')
        prior.create(base,'v1.14',settings={'surface':'adaptive_paper'})
        paths.append(prior.path)
        older=bookstore.Catalog(base/'MangaDecensor'/'Test-1.21'/'library.sqlite3')
        older.create(base,'v1.21',settings={'surface':'adaptive_paper'})
        paths.append(older.path)
        prior22=bookstore.Catalog(base/'MangaDecensor'/'Test-1.22'/'library.sqlite3')
        prior22.create(base,'v1.22',settings={'surface':'adaptive_paper'})
        paths.append(prior22.path)
        prior23=bookstore.Catalog(base/'MangaDecensor'/'Test-1.23'/'library.sqlite3')
        prior23.create(base,'v1.23',settings={'surface':'adaptive_paper'})
        paths.append(prior23.path)
        prior24=bookstore.Catalog(base/'MangaDecensor'/'Test-1.24'/'library.sqlite3')
        prior24.create(base,'v1.24',settings={'surface':'adaptive_paper'})
        paths.append(prior24.path)
        prior25=bookstore.Catalog(base/'MangaDecensor'/'Test-1.25'/'library.sqlite3')
        prior25.create(base,'v1.25',settings={'surface':'adaptive_paper'})
        paths.append(prior25.path)
        previous=bookstore.Catalog(base/'MangaDecensor'/'Test-1.26'/'library.sqlite3')
        previous.create(base,'v1.26',settings={'surface':'flat'})
        paths.append(previous.path)
        stable=bookstore.Catalog(base/'MangaDecensor'/'Stable'/'library.sqlite3')
        stable.create(base,'stable',settings={'surface':'adaptive_paper'})
        paths.append(stable.path)
        earlier=bookstore.Catalog(base/'MangaDecensor'/'Preview-1.0.37'/'library.sqlite3')
        earlier.create(base,'previous preview',settings={'surface':'adaptive_paper'})
        paths.append(earlier.path)
        before=list(map(digest,paths))
        now=bookstore.Catalog()
        assert now.path==base/'EroMangaDecensor'/'library-v2.sqlite3'
        assert now.latest(base)['title']=='previous preview' and now.latest(base)['settings']['surface']=='adaptive_paper'
        now.create(base,'latest',settings={'surface':'auto'})
        assert before==list(map(digest,paths))
        import angle_step
        assert bookstore.Catalog().latest(base)['title']=='latest'
        old_steps=previous.path.with_name('rotation.json')
        old_steps.write_text('{"degrees": 0.35}', encoding='utf-8')
        assert angle_step.read()==.35
        angle_step.write(1.25)
        assert angle_step.read()==1.25 and '0.35' in old_steps.read_text(encoding='utf-8')
        import bookmode
        settings=earlier.path.parent/'books'/bookmode._file(base).name
        settings.parent.mkdir()
        settings.write_text('{"block_type":"edge"}',encoding='utf-8')
        assert bookmode.read(base)=='edge'
        assert bookmode.remember(base,'uniform')
        assert bookmode.read(base)=='uniform' and 'edge' in settings.read_text(encoding='utf-8')
        import ui_locale
        old_lang=earlier.path.with_name('language.json')
        old_lang.write_text('{"language":"ja"}',encoding='utf-8')
        assert ui_locale.preference()=='ja'
        ui_locale.save('zh')
        assert ui_locale.preference()=='zh' and 'ja' in old_lang.read_text(encoding='utf-8')
        with patch.dict(os.environ, MANGADECENSOR_PREFS_DIR=str(base/'clean')):
            assert ui_locale.preference()=='en' and angle_step.read()==1.
            assert not bookstore.Catalog().latest(base)
        with patch.dict(os.environ, MANGADECENSOR_PREFS_DIR=str(base/'v1-profile')):
            old=bookstore.Catalog(base/'v1-profile'/'library.sqlite3')
            old.create(base,'v1 book',settings={'surface':'adaptive_paper','book_color':False})
            fingerprint=digest(old.path)
            copied=bookstore.Catalog()
            assert copied.latest(base)['title']=='v1 book' and copied.path!=old.path
            copied.create(base,'v2 book',settings={'plan':'color'})
            assert old.latest(base)['title']=='v1 book' and digest(old.path)==fingerprint
            assert bookstore.Catalog().latest(base)['title']=='v2 book'
        print('Independent profile, preview import and isolated preferences OK',flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        db(Path(tmp))
