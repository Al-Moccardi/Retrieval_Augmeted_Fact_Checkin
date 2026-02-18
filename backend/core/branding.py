from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


ALLOWED_EXTS = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class BrandingPaths:
    """Filesystem locations for branding assets."""

    data_root: Path

    @property
    def branding_dir(self) -> Path:
        d = (self.data_root / "branding")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _glob(self, stem: str) -> list[Path]:
        out: list[Path] = []
        for ext in ALLOWED_EXTS:
            out += list(self.branding_dir.glob(stem + ext))
        return out

    def find_logo(self, side: str) -> Optional[Path]:
        """Return current logo path for side ('left'|'right') if present."""
        side = (side or "").lower().strip()
        if side not in ("left", "right"):
            return None
        items = self._glob(f"logo_{side}")
        return items[0] if items else None

    def save_logo(self, side: str, filename: str, content: bytes) -> Path:
        """Save a logo, replacing any previous file for that side."""
        side = (side or "").lower().strip()
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            # default to .png if extension is unknown
            ext = ".png"

        # remove old versions
        for p in self._glob(f"logo_{side}"):
            try:
                p.unlink()
            except Exception:
                pass

        out = self.branding_dir / f"logo_{side}{ext}"
        out.write_bytes(content)
        return out
