"""2.0 本机标注库。仅保存参数与进度，不存图像，不写入原图目录。"""
from ui_locale import tr
import app_info as product
from contextlib import contextmanager, closing
from datetime import datetime
from pathlib import Path
import os, sqlite3, json, time, zlib, tempfile
from clean_batch import META, FORMAT, DONE, digest, checked

def location():
    return product.data_root()/'library-v2.sqlite3'

def seed_library(dest):
    """首次启动时只读旧库，拷贝独立快照。并发启动时只允许一个快照成为新库。"""
    if dest.exists():return
    old_name='library.sqlite3'
    source=dest.with_name(old_name)
    if not source.is_file():
        if product.custom_data():return
        source=product.previous_file(old_name)
    if source is None:
        source=product.legacy_root()/old_name
        for version in ('2.6-Test','2.5-Test','2.4-Test','2.3.0','2.2.1-Test','2.2-Test','2.1-Test'):
            previous=source.parent/version/old_name
            if previous.is_file():
                source=previous
                break
    if dest.exists() or not source.is_file():return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/dest.name
        with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as old:
            with closing(sqlite3.connect(stage)) as new:
                old.backup(new)
        try:
            if os.name=='nt':stage.rename(dest)  # Windows 上目标存在时不会覆盖
            else:os.link(stage,dest)
        except FileExistsError:pass

def key(path):
    return os.path.normcase(os.path.abspath(str(path)))

def encode(data):
    return zlib.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8'),2)

def decode(blob):
    return json.loads(zlib.decompress(blob))

def date(stamp):
    return datetime.fromtimestamp(stamp/1e9).strftime('%Y-%m-%d %H:%M')

class Catalog:
    def __init__(self,path=None):
        self.path=Path(path) if path else location()
        self.error=None
        try:self.setup()
        except Exception as exc:self.error=str(exc)

    def setup(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path==location():
            seed_library(self.path)
        db=sqlite3.connect(str(self.path),timeout=2)
        try:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY, source TEXT NOT NULL, folder TEXT NOT NULL, scope TEXT NOT NULL,
                title TEXT NOT NULL, changed INTEGER NOT NULL, cursor TEXT NOT NULL, prefs TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS by_source ON sessions(source,scope,changed);
            CREATE TABLE IF NOT EXISTS sheets (
                sid INTEGER NOT NULL, page TEXT NOT NULL, name TEXT NOT NULL, total INTEGER NOT NULL,
                payload BLOB NOT NULL, version INTEGER NOT NULL,
                PRIMARY KEY(sid,page));
            CREATE TABLE IF NOT EXISTS exports (
                source TEXT NOT NULL, file TEXT NOT NULL, PRIMARY KEY(source,file));
            """)
        finally:db.close()
        self.error=None

    @contextmanager
    def connect(self,write=False):
        if self.error:self.setup()
        db=sqlite3.connect(str(self.path),timeout=1.5)
        db.row_factory=sqlite3.Row
        try:
            with db:
                if write:db.execute('BEGIN IMMEDIATE')
                yield db
        finally:db.close()

    def list(self,folder=None,scope='',limit=30):
        terms=['scope=?']
        args=[key(scope) if scope else '']
        if folder is not None:
            terms.append('source=?')
            args.append(key(folder))
        else:
            terms.append('id=(SELECT id FROM sessions b WHERE b.source=a.source AND b.scope=a.scope ORDER BY changed DESC,id DESC LIMIT 1)')
        sql="""SELECT a.*, (SELECT count(*) FROM sheets WHERE sid=a.id) AS pages,
               (SELECT coalesce(sum(total),0) FROM sheets WHERE sid=a.id) AS boxes FROM sessions a WHERE """
        with self.connect() as db:
            rows=db.execute(sql+' AND '.join(terms)+' ORDER BY changed DESC,id DESC LIMIT ?',(*args,limit)).fetchall()
        return [dict(r,settings=json.loads(r['prefs'])) for r in rows]

    def latest(self,folder=None,scope=''):
        rows=self.list(folder,scope,1)
        return rows[0] if rows else None

    def create(self,folder,title,docs=None,cursor='',settings=None,scope=''):
        folder=Path(folder).resolve()
        values=[(os.path.normcase(n),n,d['count'],encode(d)) for n,d in (docs or {}).items()]
        with self.connect(True) as db:
            sid=db.execute('INSERT INTO sessions(source,folder,scope,title,changed,cursor,prefs) VALUES (?,?,?,?,?,?,?)',
                (key(folder),str(folder),key(scope) if scope else '',title,time.time_ns(),cursor,json.dumps(settings or {}))).lastrowid
            db.executemany('INSERT INTO sheets(sid,page,name,total,payload,version) VALUES (?,?,?,?,?,1)',
                           ((sid,*v) for v in values))
        return sid

    def page(self,sid,name):
        if not sid:return None,0
        with self.connect() as db:
            row=db.execute('SELECT payload,version FROM sheets WHERE sid=? AND page=?',(sid,os.path.normcase(name))).fetchone()
        return (decode(row[0]),row[1]) if row else (None,0)

    def save(self,sid,name,doc,version):
        # 乐观并发控制，另一个窗口改过同一页时不会覆盖它。
        p=os.path.normcase(name)
        payload=encode(doc)
        with self.connect(True) as db:
            old=db.execute('SELECT version FROM sheets WHERE sid=? AND page=?',(sid,p)).fetchone()
            if (old[0] if old else 0)!=version:
                raise ValueError(tr('其他窗口已修改此页。请导出当前页作为副本，再重新打开漫画。'))
            if not db.execute('UPDATE sessions SET cursor=?,changed=? WHERE id=?',(name,time.time_ns(),sid)).rowcount:
                raise ValueError(tr('找不到当前草稿。'))
            db.execute('INSERT OR REPLACE INTO sheets(sid,page,name,total,payload,version) VALUES(?,?,?,?,?,?)',
                       (sid,p,name,doc['count'],payload,version+1))
        return version+1

    def touch(self,sid,cursor=None,settings=None):
        if not sid:return
        prefs=json.dumps(settings) if settings is not None else None
        with self.connect(True) as db:
            db.execute('UPDATE sessions SET cursor=coalesce(?,cursor),prefs=coalesce(?,prefs),changed=? WHERE id=?',
                       (cursor,prefs,time.time_ns(),sid))

    def restore(self,api,session,names,progress,stop):
        folder=Path(session['folder'])
        with self.connect() as db:
            rows={row['page']:row for row in db.execute('SELECT * FROM sheets WHERE sid=?',(session['id'],))}
        docs,issues,versions={},{},{}
        for j,name in enumerate(names,1):
            if stop.is_set():raise InterruptedError(tr('已取消恢复。'))
            if j==1 or j%10==0 or j==len(names):progress(j,len(names))
            row=rows.get(os.path.normcase(name))
            if not row:continue
            versions[name]=row['version']
            try:
                doc=decode(row['payload'])
                if digest(checked(folder,name))!=doc['source_sha256']:
                    raise ValueError(tr('原图已变化，已跳过旧标注。'))
                size=doc['image_size_wh']
                if len(api.decode_marks(doc,size))!=row['total']:raise ValueError(tr('旧标注不完整。'))
                api.held_from(doc,size)
                docs[name]=doc
            except Exception as exc:issues[name]=str(exc)[:120]
        return docs,issues,versions

    def capture(self,job,cursor,active_sid):
        """检测结果进入新记录。已有版本或并行打开的其他工作不被覆盖。"""
        import hashlib
        import clean_beta as api
        live=self.latest(job.source)
        if live and active_sid!=live['id']:return
        result={}
        for index,row in enumerate(job.pages):
            if row.get('input_kind')=='blank' and not row.get('count'):continue
            buf=job.paths(index)['detections.json'].read_bytes()
            if hashlib.sha256(buf).hexdigest()!=row['marks_hash']:raise ValueError(tr('批次标注已更新。'))
            doc=json.loads(buf.decode('utf-8-sig'))
            size=doc['image_size_wh']
            if len(api.decode_marks(doc,size))!=row['count']:raise ValueError(tr('框数不符。'))
            doc['source_sha256']=row['hash']
            doc['input_kind']='manual' if row.get('input_kind')=='manual' else 'import'
            result[row['name']]=doc
        import algorithms
        prefs=dict(plan=algorithms.default(job.surface,job.book_color),recursive=job.doc['recursive'],scanner=job.scanner,fmt=job.fmt,book_color=job.book_color,block_type=job.block_type,clean_strength=job.clean_strength,surface=job.surface,
                   method=job.method,output=str(job.root))
        self.create(job.source,tr('自动检测结果'),result,cursor,prefs)

    def register(self,source,manifest):
        with self.connect(True) as db:
            db.execute('INSERT OR IGNORE INTO exports VALUES(?,?)',(key(source),str(Path(manifest).absolute())))

    def discover(self,folder):
        """只查看该原图目录同名的结果目录及曾打开过的清单。要求清单声明的原图目录精确匹配。"""
        folder=Path(folder).resolve()
        candidates=set()
        try:
            with self.connect() as db:
                candidates.update(Path(row[0]) for row in db.execute('SELECT file FROM exports WHERE source=?',(key(folder),)))
        except (OSError,sqlite3.Error):pass
        try:
            for sub in folder.parent.iterdir():
                if sub.name.casefold().startswith(folder.name.casefold()+'_'):
                    candidates.add(sub/META)
        except OSError:pass
        result=[]
        for path in candidates:
            try:
                if not path.is_file():continue
                meta=json.loads(path.read_text('utf-8-sig'))
                if meta.get('format')!=FORMAT or key(meta['source'])!=key(folder):continue
                valid=[p for p in meta['pages'] if p.get('status') in DONE and p.get('hash') and p.get('marks_hash')]
                if not valid:continue
                label=str(meta.get('version',tr('旧批次')))
                if '5.5' in label:label='Clean 5.5'
                result.append(dict(path=path,title=label,pages=len(valid),boxes=sum(int(p['count'] or 0) for p in valid),
                    edited=sum(p.get('status')=='edited' for p in valid),changed=path.stat().st_mtime_ns,
                    recursive=bool(meta.get('recursive'))))
            except (OSError,ValueError,KeyError,TypeError,AttributeError):continue
        return sorted(result,key=lambda z:z['changed'],reverse=True)
