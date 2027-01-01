"""编辑器内的离线帮助。"""
from ui_locale import tr
import sys
import tkinter as tk
import app_info as product
import brand

GROUPS=(
    (tr('文件与翻页'),(
        ('Ctrl + L',tr('打开漫画文件夹')),
        ('Ctrl + O',tr('打开单张图片')),
        ('Ctrl + B',tr('漫画管理 · 先标注，复核后导出')),
        ('PgUp / PgDn',tr('上一页或下一页')),
        ('Ctrl + S',tr('保存标注或更新复核页')),
        ('Ctrl + Shift + S',tr('导出当前页或更新批次')),
        (None,tr('多选')),
        (tr('Ctrl + 单击'),tr('在画布或列表中选中或取消一个框')),
        (tr('Shift + 单击'),tr('按框号连续选择')),
        ('Ctrl + A',tr('选中本页所有框')),
        ('Delete',tr('删除所选框')),
    )),
    (tr('选框与预览'),(
        (tr('恢复算法'),tr('整本默认，本框菜单可单独指定')),
        (tr('双击色块'),tr('局部补框，双击边线加点')),
        ('N / A',tr('手绘双框 / 当前页自动选框')),
        ('Ctrl + D',tr('复制选中的框及其设置')),
        (tr('清空本页'),tr('保留待定框，Ctrl+Z 恢复本页选框')),
        ('G / I / O',tr('整体、内框、外框')),
        ('Ctrl + Z / Y',tr('撤销或重做')),
        (tr('像素诊断'),tr('选框后查看各步改动，单击像素查看记录')),
        (tr('按住空格'),tr('临时查看原图')),
        ('Esc',tr('取消选择并回到编辑')),
    )),
)


def show_license(parent, font):
    """独立运行 EXE 时也能离线查阅许可和依赖声明。"""
    from pathlib import Path
    from tkinter.scrolledtext import ScrolledText
    sources = (('GNU GPLv3', 'LICENSE'), (tr('第三方声明'), 'ThirdPartyNotices.txt'),
               ('OpenCV', 'OpenCV-LICENSE.txt'), (tr('OpenCV 第三方声明'), 'OpenCV-LICENSE-3RD-PARTY.txt'))
    win = tk.Toplevel(parent)
    win.transient(parent)
    win.title(tr('许可与声明 · ') + product.TITLE)
    win.configure(bg='#10161d', padx=14, pady=12)
    def close():
        win.destroy()
        if parent.winfo_exists():
            parent.grab_set()
            parent.focus_set()
    win.protocol('WM_DELETE_WINDOW', close)
    win.bind('<Escape>', lambda e: close())
    tk.Label(win, text=tr('© 2026 MangaDecensor contributors  ·  GPL-3.0-only\n可按 GNU GPL 第 3 版修改与再分发本程序。程序不提供担保。第三方组件适用各自的许可。'),
             font=(font, -13), bg=win['bg'], fg='#d9faf4', justify='left').pack(anchor='w')
    bar = tk.Frame(win, bg=win['bg'])
    bar.pack(fill='x', pady=9)
    area = ScrolledText(win, font=('Consolas', -13), width=84, height=21, wrap='word',
                        bg='#19232e', fg='#eaf1f6', padx=10, pady=8, relief='flat')
    area.pack(fill='both', expand=True)
    def load(filename):
        try:
            folder = Path(__file__).resolve().parent
            if not getattr(sys, 'frozen', False):
                folder = folder.parent
            s = (folder / filename).read_text(encoding='utf-8-sig')
        except OSError:
            s = tr('缺少文件 ') + filename + tr('，请从同版本完整发行包中查阅。')
        area.configure(state='normal')
        area.delete('1.0', 'end')
        area.insert('1.0', s)
        area.yview_moveto(0)
        area.configure(state='disabled')
    for name, filename in sources:
        tk.Button(bar, text=name, command=lambda f=filename: load(f), relief='flat',
                  bg='#293b4a', fg='white', font=(font,-13)).pack(side='left', padx=2)
    tk.Button(bar, text=tr('返回'), command=close, bg='#79e4ce', relief='flat',
              font=(font,-13)).pack(side='right')
    load('LICENSE')
    win.update_idletasks()
    win.geometry(f'+{max(0,parent.winfo_rootx())}+{max(0,parent.winfo_rooty())}')
    win.grab_set()
    area.focus_set()
    return win


def show(parent,font):
    if parent.grab_current() is not None:return
    win=tk.Toplevel(parent)
    win.withdraw()
    win.transient(parent)
    win.title(tr('使用帮助  ·  ')+product.TITLE)
    win.configure(bg='#10161d',padx=16,pady=8)
    win.resizable(False,False)
    top=tk.Frame(win,bg=win['bg'])
    top.pack(fill='x')
    mark=tk.Canvas(top,width=33,height=33,bg=top['bg'],highlightthickness=0,bd=0)
    mark.pack(side='left')
    brand.draw(mark)

    def label(box,text,size=14,fg='#eaf1f6',bold=False):
        return tk.Label(box,text=text,bg=box['bg'],fg=fg,anchor='w',justify='left',bd=0,pady=0,
                        font=(font,-size,'bold' if bold else 'normal'))
    label(top,product.TITLE,20,bold=True).pack(side='left',padx=9)
    tk.Button(top,text=tr('GPL-3.0-only · 许可与声明'),name='license',command=lambda:show_license(win,font),
              font=(font,-13),bg='#19232e',fg='#79e4ce',cursor='hand2',relief='flat').pack(side='right')
    body=tk.Frame(win,bg=win['bg'])
    body.pack(fill='x',pady=6)
    for i,(heading,items) in enumerate(GROUPS):
        box=tk.Frame(body,bg='#19232e',padx=10,pady=6)
        box.grid(row=0,column=i,padx=(10 if i else 0,0),sticky='nsew')
        label(box,heading,15,'#79e4ce',True).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,7))
        for j,(key,action) in enumerate(items,1):
            if key is None:
                label(box,action,15,'#79e4ce',True).grid(row=j,column=0,columnspan=2,sticky='w',pady=(6,4))
                continue
            label(box,key,13,'#9acafe',True).grid(row=j,column=0,sticky='w',pady=1,padx=(0,10))
            label(box,action,13).grid(row=j,column=1,sticky='w')
    label(win,tr('在顶部选择平涂、网点或彩色。右侧可为单个框指定算法，边缘自动判断。'),13,'#c6d3df').pack(anchor='w')
    label(win,tr('金色主框是最后加入的框或连选终点。修改恢复算法或不透明度会影响所有选中的框。'),13,'#c6d3df').pack(anchor='w')
    label(win,tr('应用到整页')+'  ·  '+tr('将主框的恢复算法和不透明度应用到本页所有框'),13,'#79e4ce',True).pack(anchor='w')
    label(win,tr('应用到整页时保留随书设置，自动不透明度逐框测量，框的位置和形状不变。按 Ctrl+Z 一次撤销。'),13,'#c6d3df').pack(anchor='w')
    label(win,tr('批量自动标注跳过已保存和已导入的页面，包括零框页。按 A 可补检当前页。'),13,'#c6d3df').pack(anchor='w')
    label(win,tr('标注自动保存在本机。单页导出会新建结果文件夹，原图保持不变。'),13,'#c6d3df').pack(anchor='w')
    label(win,tr('复核已有批次时，更新本页会备份上次结果。'),13,'#c6d3df').pack(anchor='w')
    bottom=tk.Frame(win,bg=win['bg'])
    bottom.pack(fill='x',pady=(7,0))
    label(bottom,tr('输出格式    PNG   /   无损 WebP'),13,'#8ea7ba').pack(side='left')
    close=tk.Button(bottom,text=tr('返回编辑'),command=win.destroy,bg='#79e4ce',fg='#102a27',bd=0,
                    activebackground='#bbf4e7',font=(font,-14,'bold'),padx=19,pady=6,cursor='hand2')
    close.pack(side='right')
    win.bind('<Escape>',lambda e:win.destroy())
    win.bind('<Return>',lambda e:win.destroy())
    win.update_idletasks()
    x=parent.winfo_rootx()+(parent.winfo_width()-win.winfo_reqwidth())//2
    y=parent.winfo_rooty()+(parent.winfo_height()-win.winfo_reqheight())//2
    win.geometry(f'+{max(0,x)}+{max(0,y)}')
    win.deiconify()
    win.grab_set()
    close.focus_set()
    return win
