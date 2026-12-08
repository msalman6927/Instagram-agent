"""Image helpers that make generated images acceptable to Instagram.

The Instagram Graph API content publishing endpoint only accepts JPEG images
whose aspect ratio is between 4:5 (portrait) and 1.91:1 (landscape). Anything
else fails container creation or ends with container status ``ERROR``.
"""

from __future__ import annotations

from io import BytesIO

INSTAGRAM_MIN_ASPECT_RATIO = 4 / 5
INSTAGRAM_MAX_ASPECT_RATIO = 1.91
INSTAGRAM_JPEG_MIME_TYPE = "image/jpeg"
INSTAGRAM_JPEG_QUALITY = 90
INSTAGRAM_MAX_WIDTH = 1440

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
WEBP_MAGIC_PREFIX = b"RIFF"


class InstagramImageError(ValueError):
    """Raised when image bytes cannot be converted for Instagram."""


def looks_like_supported_image(image_bytes: bytes) -> bool:
    if len(image_bytes) < 16:
        return False
    return (
        image_bytes.startswith(JPEG_MAGIC)
        or image_bytes.startswith(PNG_MAGIC)
        or (image_bytes.startswith(WEBP_MAGIC_PREFIX) and image_bytes[8:12] == b"WEBP")
    )


def _crop_box(width: int, height: int) -> tuple[int, int, int, int] | None:
    ratio = width / height
    if ratio < INSTAGRAM_MIN_ASPECT_RATIO:
        # Too tall: crop height to 4:5.
        new_height = int(round(width / INSTAGRAM_MIN_ASPECT_RATIO))
        top = (height - new_height) // 2
        return (0, top, width, top + new_height)
    if ratio > INSTAGRAM_MAX_ASPECT_RATIO:
        # Too wide: crop width to 1.91:1.
        new_width = int(round(height * INSTAGRAM_MAX_ASPECT_RATIO))
        left = (width - new_width) // 2
        return (left, 0, left + new_width, height)
    return None


def ensure_instagram_jpeg(image_bytes: bytes) -> bytes:
    """Return JPEG bytes with an Instagram-supported aspect ratio."""
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise InstagramImageError("Pillow is required for image conversion.") from exc

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            image = source
            box = _crop_box(*image.size)
            if box is not None:
                image = image.crop(box)
            if image.width > INSTAGRAM_MAX_WIDTH:
                new_height = int(round(image.height * INSTAGRAM_MAX_WIDTH / image.width))
                image = image.resize((INSTAGRAM_MAX_WIDTH, new_height))
            if image.mode != "RGB":
                if image.mode in ("RGBA", "LA", "P"):
                    rgba = image.convert("RGBA")
                    background = Image.new("RGB", rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=rgba.getchannel("A"))
                    image = background
                else:
                    image = image.convert("RGB")
            output = BytesIO()
            image.save(
                output,
                format="JPEG",
                quality=INSTAGRAM_JPEG_QUALITY,
                optimize=True,
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InstagramImageError("Image data could not be decoded.") from exc
    return output.getvalue()
