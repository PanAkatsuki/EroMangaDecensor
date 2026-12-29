"""单页待定框复核。浏览或关闭不会修改选区，加入后可撤销。"""
from ui_locale import tr
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
from detector import corners


def review(editor, items):
    if not items:
        return
    root = editor.root
    bg, panel, text, accent = '#10161d', '#20303f', '#edf4f7', '#79e4ce'
    face = 'Microsoft YaHei UI'
    win = tk.Toplevel(root)
    win.title(tr('查看待定框'))
    win.configure(bg=bg)
    win.transient(root)
    win.geometry('640x490')
    win.minsize(480,360)
    title = tk.Label(win, bg=bg, fg=text, font=(face,12,'bold'), anchor='w')
    title.pack(fill='x', padx=18, pady=(15,3))
    caption = tk.Label(win, bg=bg, fg='#afbdcb', font=(face,9), anchor='w')
    caption.pack(fill='x', padx=18, pady=(0,12))
    bar = tk.Frame(win, bg=bg)
    bar.pack(side='bottom', fill='x', padx=16, pady=14)
    canvas = tk.Canvas(win, bd=0, highlightthickness=0, bg='#090e13')
    canvas.pack(fill='both', expand=True, padx=16)
    index = 0

    def paint(event=None):
        r, why = items[index]
        title.configure(text=tr('待定框  {0} / {1}     {2}', f'{index + 1}', f'{len(items)}', f'{why}'))
        score = '—' if r.score is None else f'{100*r.score:.1f}'
        caption.configure(text=tr('原评分 {0}     {1} × {2} px     仅供检查，加入检测框后才会参与修复。', f'{score}', f'{r.w:.1f}', f'{r.h:.1f}'))
        w, h = max(2,canvas.winfo_width()), max(2,canvas.winfo_height())
        zoom = min(6., float(np.min(np.array((w,h))/(2*r.extent()+max(48,r.w*.7)))))
        origin = np.array([w/2,h/2])-zoom*r.center()
        x,y = -origin/zoom
        tile = editor.im.transform((w,h), Image.Transform.AFFINE, (1/zoom,0,x,0,1/zoom,y),
                                  Image.Resampling.NEAREST if zoom>2 else Image.Resampling.BILINEAR,
                                  fillcolor='#090e13')
        canvas.delete('all')
        canvas.photo = ImageTk.PhotoImage(tile)
        canvas.create_image(0,0,anchor='nw',image=canvas.photo)
        xy = (corners(r.box())*zoom+origin).ravel().tolist()
        canvas.create_polygon(*xy, fill='', outline=bg, width=3)
        canvas.create_polygon(*xy, fill='', outline='#ffbd69', width=2, dash=(7,4))

    def step(by):
        nonlocal index
        index = (index+by)%len(items)
        paint()

    def accept():
        r = items[index][0]
        win.destroy()
        editor.commit(editor.regions+(r,), len(editor.regions))
        editor.fit(r)
        editor.msg(tr('已加入一个待定框。按 Ctrl+Z 可撤销，按 Ctrl+S 保存。'))

    def button(label, action, side='left', primary=False):
        b = tk.Button(bar, text=label, font=(face,10), command=action, padx=12, pady=6,
                      relief='flat', bd=0, bg=accent if primary else panel,
                      fg=bg if primary else text, cursor='hand2')
        b.pack(side=side,padx=3)
        return b

    if len(items)>1:
        button(tr('上一个'),lambda:step(-1))
        button(tr('下一个'),lambda:step(1))
    button(tr('加入检测框'),accept,'right',True)
    button(tr('关闭'),win.destroy,'right')
    win.bind('<Left>',lambda _:step(-1))
    win.bind('<Right>',lambda _:step(1))
    win.bind('<Escape>',lambda _:win.destroy())
    canvas.bind('<Configure>',paint)
    win.grab_set()
    win.focus_set()

