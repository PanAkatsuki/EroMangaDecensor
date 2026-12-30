"""The three restoration choices and the v1 annotation adapter.

The flat/halftone key is kept on disk for older readers.  New code makes
one choice, including for explicit monochrome boxes inside a color book.
"""
from dataclasses import replace
import surfaces
from ui_locale import tr

FLAT = surfaces.DEFAULT
GRID = surfaces.GRID
COLOR = 'color'
KEYS = (FLAT, GRID, COLOR)
CLI = {'flat': FLAT, 'halftone': GRID, 'color': COLOR}


def choices():
    return {FLAT: tr('平涂'), GRID: tr('网点'), COLOR: tr('彩色')}


def check(value):
    if value == 'halftone':
        return GRID
    if not isinstance(value, str) or value not in KEYS:
        raise ValueError(tr('恢复方式无效，可选 ')+'、'.join(choices().values()))
    return value


def default(surface, book_color=False):
    if book_color or surface == COLOR:
        return COLOR
    return surfaces.current(surface)


def override(region, surface):
    """Resolve v1's independent nullable flags before changing the book."""
    if region.color_override is True:
        return COLOR
    if region.color_override is None and (region.surface_override is None or region.book_color):
        return None
    return surfaces.current(region.surface_override or (FLAT if surface == COLOR else surface))


def effective(region, surface):
    return override(region, surface) or default(surface, region.book_color)


def set_override(region, choice):
    if choice is not None:
        choice=check(choice)
    return replace(region, color_override=None if choice is None else choice == COLOR,
                   surface_override=choice if choice in (FLAT, GRID) else None)


def normalize(region, surface):
    choice = override(region, surface)
    if choice is None and region.surface_override is None:
        return region
    return set_override(region, choice)


def bind(regions, surface, color):
    return tuple(replace(normalize(r, surface), book_color=color) for r in regions)


def from_document(doc, fallback=FLAT):
    if 'plan' in doc:
        return check(doc['plan'])
    return default(doc.get('surface', fallback), doc.get('book_color', False))


def resolve(regions, plan, surface):
    """Freeze all overrides once for preview, inspection and export."""
    plan=check(plan)
    mono = surface if plan == COLOR else plan
    return bind(regions, mono, plan == COLOR), surfaces.current(mono)


def serialize(region, index, stats, surface):
    record=region.json(index,stats)
    if surface is not None:
        record['plan_override']=override(region,surface)
    return record
