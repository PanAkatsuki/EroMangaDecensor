# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 MangaDecensor contributors
# You may redistribute and modify this program under version 3 only of
# the GNU General Public License. It comes without any warranty. See LICENSE.
"""EroMangaDecensor | Windows 图形界面入口。"""
from ui_locale import tr
import app_info as product
import os
import sys
import multiprocessing

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'


def main():
    if sys.argv[1:]==['--version']:
        print(product.TITLE)
        return
    from pathlib import Path
    import argparse
    import tkinter as tk
    from tkinter import messagebox
    import clean_beta as app
    from export_format import DEFAULT, OPTIONS
    if '--export' in sys.argv[1:]:
        sys.argv.remove('--export')
        try:app.cli()
        except SystemExit as exc:
            if exc.code:messagebox.showerror(product.TITLE,tr('处理未完成，请检查输入、标注和输出目录。'))
            raise
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',action='version',version=product.TITLE)
    parser.add_argument('image',type=Path,nargs='?')
    parser.add_argument('--marks',type=Path)
    parser.add_argument('--book',type=Path,help=tr('选择原图目录并打开漫画'))
    parser.add_argument('--batch-marks',type=Path,help=tr('打开批量窗口并导入旧批次，不自动执行'))
    parser.add_argument('--format',choices=tuple(OPTIONS),default=DEFAULT)
    parser.add_argument('--scan-only',type=Path,metavar='JSON',help=tr('仅检测单张图片，写出新的选框 JSON 文件'))
    parser.add_argument('--compare-clean',action='store_true',help=tr('单页启动后放大首个框，查看边缘净化前后'))
    parser.add_argument('--focus-frame',type=int,help=tr('打开单张图片后定位选框，编号从 1 开始。'))
    parser.add_argument('--edit-inner',action='store_true',help=tr('打开编辑器后选中内框工具。'))
    app.cli_options(parser)
    args=parser.parse_args()
    if args.image and not (args.book or args.batch_marks or args.marks or args.scan_only):
        if args.image.is_dir():args.book,args.image=args.image,None
        elif args.image.name.lower()=='batch.json':args.batch_marks,args.image=args.image,None
    if args.book and (args.image or args.marks or args.scan_only or args.batch_marks):parser.error(tr('--book 请单独使用。'))
    if args.batch_marks and (args.image or args.marks or args.scan_only):
        parser.error(tr('--batch-marks 请单独使用'))
    if args.focus_frame is not None and (not args.image or args.focus_frame<1 or args.scan_only or args.compare_clean):
        parser.error(tr('--focus-frame 需要一张原图和一个从 1 开始的编号。'))
    if args.compare_clean:
        if not args.image or args.image.is_dir() or args.scan_only or args.block_type=='uniform':
            parser.error(tr('--compare-clean 需要一张原图及分区模式。'))
        args.block_type='edge'
    if args.scan_only is not None:
        import json
        from clean_batch import digest
        if not args.image or args.marks:parser.error(tr('--scan-only 需要指定原图，不能和 --marks 同时使用'))
        im=app.open_rgb(args.image)
        kind,scanner=app.cli_choice(args)
        boxes=app.detect_page(im,scanner)[1]
        doc={'surface':app.surfaces.current(args.surface or app.surfaces.DEFAULT),'block_type':kind,'scanner':scanner,'version':product.TITLE,'image_size_wh':im.size,'source_sha256':digest(args.image),
             'count':len(boxes),'detections':[r.json(i,{}) for i,r in enumerate(boxes,1)]}
        with args.scan_only.open('x',encoding='utf8') as f:
            json.dump(doc,f,ensure_ascii=False,indent=2)
        return
    root=tk.Tk()
    ui=app.Editor(root,args.format,args.block_type,app.bookmode.SCANNER,app.cli_clean(args),app.cli_surface(args))
    ui.focus_frame=args.focus_frame
    if args.edit_inner:
        ui.target='inner'
        ui.sync_targets()
    if args.compare_clean:
        ui.compare_on_load=True
        ui.initial_block_type='edge'
    if args.book:
        root.after(100,lambda:ui.open_book(args.book))
    elif args.batch_marks:
        def show_import():
            ui.batch()
            ui.batch_window.next_type=args.block_type
            import json
            try:doc=json.loads(args.batch_marks.read_text('utf-8-sig'))
            except (OSError,ValueError):doc={}
            if isinstance(doc,dict) and type(doc.get('book_color')) is bool:
                ui.batch_window.next_color=doc['book_color']
            if not args.surface:
                if isinstance(doc,dict) and isinstance(doc.get('surface'),str) and doc['surface'] in app.surfaces.OPTIONS:
                    ui.batch_window.next_surface=app.surfaces.current(doc['surface'])
            ui.batch_window.import_marks(args.batch_marks)
        root.after(100,show_import)
    elif args.image:
        try:
            path=args.image.absolute()
            if not path.is_file():raise ValueError(tr('请选择一个图片文件。'))
            if args.marks and args.marks.is_dir():
                ui.mark_directory=args.marks.absolute()
                ui.load(path)
            elif args.marks and args.marks.name.lower()=='batch.json':
                import json
                doc=json.loads(args.marks.read_text('utf-8-sig'))
                ui.initial_color=app.bookmode.check_color(doc.get('book_color',False))
                ui.previous_marks=app.previous_index(args.marks,path)
                ui.initial_block_type,ui.scanner=app.cli_choice(args)
                ui.load(path)
            elif args.marks:
                from clean_batch import digest
                kind,scanner=app.cli_choice(args)
                ui.initial_block_type=kind
                ui.scanner=scanner
                image,regions,held=app.prepare_full(path,args.marks)
                ui.initial_color=app.book_default(image,regions)
                image.close()
                ui.saved_visits[path]=(digest(path),regions,held)
                ui.page_items=ui.folder_pages(path)
                ui.load(path,position=ui.page_items.index(path))
            else:ui.load(path)
        except Exception as exc:messagebox.showerror(tr('打开图片'),str(exc),parent=root)
    root.mainloop()


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
