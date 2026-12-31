"""Validation and metadata removal for images uploaded to the chat.

Kept free of Streamlit so it can be unit-tested. Every failure raises
ImageValidationError with a message that is safe to show to the user.
"""

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = ("JPEG", "PNG")
# Some phones save JPEGs with extra frames. Pillow's JPEG opener reports those as MPO.
JPEG_FORMATS = ("JPEG", "MPO")
MAX_IMAGE_SIZE_MB = 5
MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096  # pixels per side


class ImageValidationError(ValueError):
    """Raised when an uploaded image cannot be used. The message is user-facing."""


def _open(data: bytes) -> Image.Image:
    """Read the header only. The allowlist keeps Pillow's other decoders away from the file."""
    return Image.open(BytesIO(data), formats=ALLOWED_FORMATS)


def to_clean_rgb(image: Image.Image) -> Image.Image:
    """Return the upright pixels of any image as a new RGB image without metadata.

    ``format`` is set to "JPEG" or "PNG" so the image can be sent as its source type.
    """
    source_format = "JPEG" if image.format in JPEG_FORMATS else "PNG"
    image = ImageOps.exif_transpose(image)

    if image.mode == "I" or image.mode.startswith("I;16"):
        # Plain conversion clips 16-bit values to white instead of scaling them.
        image = image.convert("I").point(lambda value: value * (1 / 256)).convert("L")
        image.info.pop("transparency", None)  # Refers to a 16-bit value.

    clean = Image.new("RGB", image.size, "white")
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        clean.paste(rgba, mask=rgba.getchannel("A"))
    else:
        clean.paste(image.convert("RGB"))
    clean.format = source_format
    return clean


def process_image_upload(data: bytes) -> Image.Image:
    """Validate an uploaded JPEG/PNG and return a clean RGB copy of it."""
    if not data:
        raise ImageValidationError("The uploaded image is empty.")
    if len(data) > MAX_IMAGE_SIZE_BYTES:
        raise ImageValidationError(
            f"This image is too large ({len(data) / (1024 * 1024):.1f} MB). "
            f"The maximum size is {MAX_IMAGE_SIZE_MB} MB."
        )

    try:
        image = _open(data)
        width, height = image.size
        if max(width, height) > MAX_IMAGE_DIMENSION:
            raise ImageValidationError(
                f"This image is {width} × {height} pixels. The maximum is "
                f"{MAX_IMAGE_DIMENSION} pixels per side. Please resize it and try again."
            )
        image.verify()
        image = _open(data)  # verify() leaves the image unusable.
        image.load()
        return to_clean_rgb(image)
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            f"This image has too many pixels. The maximum is {MAX_IMAGE_DIMENSION} "
            "pixels per side. Please resize it and try again."
        ) from exc
    except UnidentifiedImageError as exc:
        raise ImageValidationError("This file is not a valid JPEG or PNG image.") from exc
    except Exception as exc:
        # Untrusted input: Pillow can raise many error types on a damaged file.
        raise ImageValidationError(
            "This image could not be read. It may be corrupted or damaged."
        ) from exc
