"""Page-local selection and one-transaction edits in the box editor."""
from dataclasses import replace

import numpy as np

import algorithms
import frame_edit as frames
from ui_locale import tr


class Selection:
    # Existing tools that navigate to a box (e.g. pixel inspection), load
    # another page or clear the primary must drop the old page's selection.
    @property
    def sel(self):
        return self._primary

    @sel.setter
    def sel(self, index):
        self._primary = self._anchor = index
        self._selected = () if index is None else (index,)

    def selected_indices(self):
        return self._selected if self.valid() else ()

    def set_selection(self, indices, primary, anchor):
        self.sel = primary
        self._selected = tuple(sorted(indices))
        self._anchor = anchor

    def _can_select(self):
        return (not self.busy and self.im is not None and self.regions
                and not self.temp and not self.drag and self.slider_start is None
                and self.mode != 'original')

    def select_all_boxes(self):
        if self._can_select():
            primary = self.sel if self.valid() else 0
            self.set_selection(range(len(self.regions)), primary, primary)
            self.show_selection()

    def extend_selection(self, i, state):
        if not self._can_select() or not 0 <= i < len(self.regions):
            return
        indices = set(self.selected_indices())
        primary = anchor = i
        if state & 1 and indices:
            anchor = self._anchor
            span = range(min(anchor, i), max(anchor, i) + 1)
            indices = indices.union(span) if state & 4 else set(span)
        elif state & 4 and i in indices:
            indices.remove(i)
            primary = self.sel if self.sel != i else min(indices, key=lambda j: (abs(j-i), j), default=None)
            anchor = primary
        else:
            indices.add(i)
        self.set_selection(indices, primary, anchor)
        self.show_selection()

    def list_multi(self, event):
        # Do not let Tk's class binding change row 0 (the page view), choose
        # a second anchor or zoom the canvas between consecutive clicks.
        row = self.list.nearest(event.y)
        bounds = self.list.bbox(row) if row > 0 else None
        if bounds and bounds[1] <= event.y < bounds[1] + bounds[3]:
            self.extend_selection(row - 1, event.state)
        return 'break'

    def show_selection(self):
        self.draw = False
        self.select_ui()
        self.overlay()
        self.canvas.focus_set()
        if len(self.selected_indices()) > 1:
            self.msg(tr('修改恢复算法或不透明度会作用于所选框。应用到整页会复制金色主框的两项设置。'))
        else:
            self.msg(tr('Ctrl + 单击增减选框，Shift + 单击连续选择。'))

    def sync_selection(self):
        indices = self.selected_indices()
        self.selection_label.config(text=tr('已选 {0}',len(indices)) if len(indices)>1 else tr('本框'))
        self.list.selection_clear(0, 'end')
        if not self.im:
            return
        # Keep the same lead row in the list and on the canvas.
        lead = self.sel + 1 if indices else 0
        for i in indices or (-1,):
            self.list.selection_set(i+1)
            gold = len(indices)>1 and i == self.sel
            self.list.itemconfig(i+1, selectbackground='#685526' if gold else '#365267',
                                 selectforeground='#ffe370' if gold else self.list['fg'])
        self.list.activate(lead)
        self.list.selection_anchor(lead)
        self.list.see(lead)

    def mixed_algorithms(self):
        return len({algorithms.override(self.regions[i],self.surface)
                    for i in self.selected_indices()}) > 1

    def mixed_opacity(self):
        return len({self.regions[i].override for i in self.selected_indices()}) > 1

    def update_selected(self, transform):
        updated = list(self.regions)
        for i in self.selected_indices():
            updated[i] = transform(updated[i])
        self.commit(tuple(updated), self.sel, keep_mode=True, retain_selection=True)

    def apply_page_properties(self):
        if not self._can_select() or not self.valid():
            return
        source = self.regions[self.sel]
        plan = algorithms.override(source, self.surface)
        # Copy intent, not the effective algorithm or measured opacity.
        # Auto must still measure each box separately.
        updated = tuple(replace(algorithms.set_override(r, plan), override=source.override)
                        for r in self.regions)
        if updated == self.regions:
            self.msg(tr('本页各框的恢复算法和不透明度设置已一致。'))
            return
        self.commit(updated, self.sel, keep_mode=True, retain_selection=True)
        self.msg(tr('已将 {0} 号框的恢复算法和不透明度应用到本页全部 {1} 个框。Ctrl+Z 撤销。',
                    f'{self.sel+1:02d}',len(updated)))

    def moved_group(self, delta):
        """Clamp both axes once for the entire group, keeping box spacing."""
        indices = self.selected_indices()
        bounds = [frames.span(self.regions[i]) for i in indices]
        low = np.min([lo for lo,hi in bounds], axis=0)
        high = np.max([hi for lo,hi in bounds], axis=0)
        delta = np.clip(delta, np.minimum(0., -low), np.maximum(0., self.im.size-high))
        # A hand-edited polygon's stored center may lie outside its outline.
        # Account for the per-box center constraint before translating.
        centers = np.asarray([self.regions[i].center() for i in indices])
        delta = np.clip(delta, np.minimum(0.,-centers.min(0)), np.maximum(0.,self.im.size-centers.max(0)))
        if not delta.any():
            return {}
        return {i:frames.move(self.regions[i], delta, self.im.size, 'both') for i in indices}

    def move_selection(self, moves):
        if not moves or not all(frames.usable(r,self.im.size) for r in moves.values()):
            return
        updated = tuple(moves.get(i,r) for i,r in enumerate(self.regions))
        self.commit(updated, self.sel, retain_selection=True)
