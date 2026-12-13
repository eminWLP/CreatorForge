"""3-Variant Thumbnail & Title A/B Generator for YouTube Studio Test & Compare."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass(slots=True)
class ThumbnailVariant:
    """Single generated 1280x720 thumbnail variant."""

    style_name: str
    image_path: Path
    headline: str


class ThumbnailABGenerator:
    """Generates 3 distinct high-contrast 1280x720 thumbnails for YouTube Test & Compare."""

    STYLES: tuple[tuple[str, tuple[int, int, int], tuple[int, int, int]], ...] = (
        ("bold_contrast", (16, 20, 28), (255, 215, 0)),
        ("minimal_editorial", (245, 245, 240), (20, 20, 24)),
        ("curiosity_split", (120, 18, 32), (255, 255, 255)),
    )

    def generate_variants(
        self,
        *,
        output_dir: Path,
        headlines: list[str],
        base_image: Path | None = None,
    ) -> list[ThumbnailVariant]:
        """Produce 3 distinct 1280x720 PNG variants with bold Turkish text overlays."""
        output_dir.mkdir(parents=True, exist_ok=True)
        variants: list[ThumbnailVariant] = []
        font = ImageFont.load_default(size=64) if hasattr(ImageFont, "load_default") else ImageFont.load_default()

        for idx, (style_name, bg_rgb, fg_rgb) in enumerate(self.STYLES):
            headline = headlines[idx % len(headlines)]
            if base_image is not None and base_image.exists():
                img = Image.open(base_image).convert("RGB").resize((1280, 720))
            else:
                img = Image.new("RGB", (1280, 720), color=bg_rgb)

            draw = ImageDraw.Draw(img)
            draw.rectangle([(40, 500), (1240, 680)], fill=(0, 0, 0))
            draw.text((70, 545), headline[:42], fill=fg_rgb, font=font)

            out_path = output_dir / f"thumb_{idx + 1}_{style_name}.png"
            img.save(out_path, format="PNG")
            variants.append(ThumbnailVariant(style_name=style_name, image_path=out_path, headline=headline))

        return variants
