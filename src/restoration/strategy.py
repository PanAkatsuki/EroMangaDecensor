"""Per-box decisions shared by measurement, texture and the final perimeter passes.

Only store observations here. A debug counter must never be required for a later
stage to see a grid. No buffers or references are shared across images.
"""
from dataclasses import dataclass
import thin_strip


@dataclass(frozen=True)
class Footprint:
    short: float
    long: float
    compact: bool

    @classmethod
    def measure(cls, sides):
        return cls(min(sides), max(sides), thin_strip.compact(sides))

    @property
    def narrow(self):
        return 8. <= self.short < 15. or self.compact

    @property
    def substrip(self):
        return self.short < 8. and self.compact

    @property
    def room_for_local_vote(self):
        return self.short >= 15.


@dataclass
class ScreenState:
    """A partial strip can validate local texture but never the entire border."""
    peer: bool = False
    fallback: bool = False
    paired: bool = False
    sections: tuple = ()
    local_applied: bool = False
    fits: tuple = ()
    short_core: bool = False

    @property
    def whole(self):
        return len(self.fits) <= 1 and all(self.sections)

    def grid_for_edge(self, frame):
        if not self.whole:
            return None
        return frame.grid or frame.verified_grid or (self.fits[0] if self.fits else None)

    def source(self, frame):
        if len(self.fits) > 1:
            return 'mixed'
        if frame.grid is not None:
            return 'page' if self.peer else 'box'
        if frame.verified_grid is not None:
            return 'verified'
        if self.fits or self.local_applied:
            return 'local'
        return 'none'

    def ordinary(self, frame, fits, opacity):
        return (frame.primary_screen and len(fits) == 1
                and frame.footprint.room_for_local_vote and .12 < opacity < .86
                and not self.peer and not self.paired)

    def recheck(self, frame):
        return (frame.v2 and frame.rim_contour is not None
                and frame.screen_eligible and self.whole)
