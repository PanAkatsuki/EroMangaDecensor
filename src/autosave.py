"""编辑器的自动保存与恢复。保持已交付图片不变，另存复核中的改动。"""
from ui_locale import tr
import surfaces
from pathlib import Path
import sys
from tkinter import filedialog,messagebox
import annotations, bookstore, bookmode
from modes import METHODS

class AutoSave:
    def init_saving(self):
        self.catalog=bookstore.Catalog()
        self.save_timer=None
        self.dirty=False
        self.save_problem=''
        self.forget_context()
        self.recent_book=None
        try:self.recent_book=self.catalog.latest()
        except Exception:pass

    def forget_context(self):
        self.sid=None
        self.sheet_version=0
        self.draft_name=None
        self.draft_scope=''
        self.draft_folder=None
        self.dirty=False
        self.save_problem=''
        self.review_base=None
        if self.save_timer:
            self.root.after_cancel(self.save_timer)
            self.save_timer=None
        if hasattr(self,'save_badge'):self.badge('')

    def badge(self,text,color='#79e4ce'):
        self.save_badge.config(text=text,fg=color)

    def connect_page(self,explicit=False):
        self.forget_context()
        page=self.path
        self.draft_folder=page.parent
        self.draft_name=page.name
        job,idx=self.batch_page if self.batch_page else (None,None)
        if job:
            self.draft_folder=job.source
            self.draft_name=job.names[idx] if getattr(job,'draft',False) else job.pages[idx]['name']
            if getattr(job,'draft',False):
                w=job.window
                self.sid=w.sid
                self.sheet_version=w.revisions.get(self.draft_name,0)
                w.last_page=self.draft_name
                if not w.disk_error:w.remember_settings()
                self.badge(tr('本地标注') if self.draft_name in w.inputs else tr('自动保存已开'))
                return ''
            self.draft_scope=job.root
            self.review_base=job.pages[idx]['marks_hash']
        try:
            session=self.catalog.latest(self.draft_folder,self.draft_scope)
            if session:
                self.sid=session['id']
                doc,self.sheet_version=self.catalog.page(self.sid,self.draft_name)
                if not job and self.initial_color is None and 'book_color' in session['settings']:
                    self.book_color=bookmode.check_color(session['settings']['book_color'])
                if not explicit and not self.batch_page:
                    if self.initial_surface is None and session['settings'].get('surface') in surfaces.OPTIONS:
                        self.surface=surfaces.current(session['settings']['surface'])
                    if self.initial_clean is None and 'clean_strength' in session['settings']:
                        self.clean_strength=session['settings']['clean_strength']
                    self.catalog.touch(self.sid,self.draft_name)
                if doc and not explicit:
                    if job and doc.get('review_base')!=self.review_base:
                        self.badge(tr('批次已有更新'),'#ffbf72')
                        return tr('已使用最新批次标注，未套用早先的复核草稿。')
                    if doc.get('source_sha256')!=self.page_hash:
                        self.badge(tr('原图有变化'),'#ffbf72')
                        return tr('原图已变化，已跳过之前保存的草稿。')
                    legacy_surface=session['settings'].get('surface',self.surface)
                    if 'surface' not in doc and legacy_surface in surfaces.OPTIONS:
                        doc=dict(doc,surface=legacy_surface)
                    regs,held=annotations.decode(sys.modules[self.__class__.__module__],doc,self.im,self.page_hash)
                    if not job and doc.get('input_kind')=='import':
                        from dataclasses import replace
                        method=session['settings'].get('method','local')
                        if method in METHODS:regs=tuple(replace(r,method=method) for r in regs)
                    self.regions,self.withheld=regs,held
                    self.badge(tr('已恢复草稿') if job else tr('已恢复标注'))
                    return tr('已恢复本页复核草稿。点“更新本页”才会写入旧批次。') if job else tr('已从本机恢复 {0} 个框。', f'{len(regs)}')
            self.badge(tr('自动保存已开'))
            return ''
        except Exception as exc:
            self.badge(tr('读取草稿失败'),'#ffbf72')
            return tr('草稿读取失败。')+str(exc)[:72]

    def schedule_save(self):
        if not self.im or not self.page_hash:return
        if self.save_timer:self.root.after_cancel(self.save_timer)
        self.dirty=True
        self.badge(tr('正在保存…'),'#ffbf72')
        self.save_timer=self.root.after(400,self.flush_draft)

    def flush_draft(self,force=False,alert=False):
        if self.save_timer:
            self.root.after_cancel(self.save_timer)
            self.save_timer=None
        if not self.im or not self.dirty and not force:return True
        if not self.page_hash:return True
        try:
            current=sys.modules[self.__class__.__module__]
            doc=annotations.snapshot(current,self.im,self.regions,self.withheld,self.page_hash,surface=self.surface)
            job,i=self.batch_page if self.batch_page else (None,None)
            draft=bool(job and getattr(job,'draft',False))
            if self.draft_name is None:
                self.draft_name=self.path.name
                self.draft_folder=self.path.parent
            if self.review_base:doc['review_base']=self.review_base
            if draft:
                w=job.window
                if w.job or w.source!=job.source or tuple(w.names)!=job.names:
                    raise ValueError(tr('页面列表已改变，请重新打开。'))
                if not w.sid and not w.new_session(tr('手动标注')):raise OSError(w.disk_error)
                self.sid=w.sid
                self.sheet_version=w.revisions.get(self.draft_name,0)
            if not self.sid:
                latest=self.catalog.latest(self.draft_folder,self.draft_scope)
                if latest:
                    self.sid=latest['id']
                else:
                    prefs=dict(plan=self.algorithm,block_type=self.block_type,book_color=self.book_color,scanner=self.scanner,clean_strength=self.clean_strength,surface=self.surface,fmt=self.output_format.get(),method=self.default_method)
                    self.sid=self.catalog.create(self.draft_folder,tr('复核草稿') if job else tr('单页编辑'),
                        cursor=self.draft_name,settings=prefs,scope=self.draft_scope)
            self.sheet_version=self.catalog.save(self.sid,self.draft_name,doc,self.sheet_version)
            self.dirty=False
            self.save_problem=''
            if not job or draft:self.saved=self.regions
            if draft:
                w.revisions[self.draft_name]=self.sheet_version
                w.disk_error=''
                w.save_status.configure(text=tr('已自动保存'),fg='#79e4ce')
                w.register_page(i,doc)
            elif not job:
                if self.path in self.saved_visits or self.mark_directory or self.previous_marks:
                    self.saved_visits[self.path]=(self.page_hash,self.regions,self.withheld)
                # 普通单页与已打开的同目录列表共用标注。
                w=self.batch_window
                if w and not w.job and w.source==self.draft_folder and self.draft_name in w.names and w.sid in (None,self.sid):
                    w.sid=self.sid
                    w.revisions[self.draft_name]=self.sheet_version
                    w.register_page(w.names.index(self.draft_name),doc)
            self.badge(tr('复核草稿已存') if self.review_base else tr('标注已保存'))
            return True
        except Exception as exc:
            self.dirty=True
            self.save_problem=str(exc)
            self.badge(tr('未保存'),'#ff8d83')
            self.msg(tr('本地标注未保存。')+self.save_problem[:84])
            if alert:messagebox.showerror(tr('标注未保存'),self.save_problem+tr('\n本页仍保留在编辑器中。请检查保存位置或导出副本。'),parent=self.root)
            return False

    def save_now(self):
        if self.busy or not self.im:return
        if self.batch_page and not getattr(self.batch_page[0],'draft',False):
            self.export()
        elif self.flush_draft(force=True,alert=True):
            self.msg(tr('已保存本页 {0} 个框。原图和已导出的图片保持不变。', f'{len(self.regions)}'))

    def open_book(self,folder=None,resume=False):
        if self.busy or not self.flush_draft(alert=True):return
        if self.batch_window and self.batch_window.running:
            self.batch_window.show()
            return
        if folder is None:
            folder=filedialog.askdirectory(title=tr('打开漫画 · 选择原图文件夹'),parent=self.root)
        if not folder:return
        self.batch()
        self.batch_window.open_book(folder,resume=resume)

    def continue_book(self):
        if self.recent_book:self.open_book(self.recent_book['folder'],True)
        else:self.open_book()

    def remember_choice(self):
        if not self.path or self.batch_page or not self.sid:return
        try:
            session=self.catalog.latest(self.draft_folder)
            if not session or session['id']!=self.sid:return
            prefs=dict(session['settings'],plan=self.algorithm,block_type=self.block_type,book_color=self.book_color,scanner=self.scanner,clean_strength=self.clean_strength,surface=self.surface,method=self.default_method,fmt=self.output_format.get())
            self.catalog.touch(self.sid,self.draft_name,prefs)
        except Exception as exc:self.msg(tr('标注偏好未保存。')+str(exc))
