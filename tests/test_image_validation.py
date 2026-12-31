"""Tests for chat image validation, from upload to the bytes sent (images are generated in code)."""

import struct
import zlib
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageCms, PngImagePlugin
from streamlit.testing.v1 import AppTest

from llm.gemini_llm import _image_part
from utils import image_validation, rate_limit
from utils.image_validation import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_SIZE_BYTES,
    ImageValidationError,
    process_image_upload,
)

RED, GREEN, WHITE = (255, 0, 0), (0, 255, 0), (255, 255, 255)
ORIENTATION, GPS_IFD = 0x0112, 0x8825


def encode(image, fmt, **options):
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def png_header(width, height):
    """A tiny PNG that claims a size but holds no pixels."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


def sent_image(image):
    """Decode what _image_part() would send. Returns (part data, image)."""
    data = _image_part(image).inline_data
    return data, Image.open(BytesIO(data.data))


def swapped_profile():
    """An sRGB profile with its red and green primaries swapped, so red pixels mean sRGB green."""
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return icc.replace(b"rXYZ", b"temp", 1).replace(b"gXYZ", b"rXYZ", 1).replace(b"temp", b"gXYZ", 1)


def assert_close(pixel, expected, tolerance=6):
    assert all(abs(a - b) <= tolerance for a, b in zip(pixel, expected, strict=True)), pixel


@pytest.fixture
def tagged():
    """Save options that put EXIF with GPS, an ICC profile and a rotation into a file."""
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # Rotate 90 degrees clockwise to display.
    exif[0x010E] = "patient name"
    exif[GPS_IFD] = {1: "N", 2: (12.0, 34.0, 56.0)}
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return {"exif": exif, "icc_profile": icc}


class TestValidImages:
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_valid_image_keeps_size_pixels_and_source_type(self, fmt):
        clean = process_image_upload(encode(Image.new("RGB", (8, 4), RED), fmt))

        assert (clean.mode, clean.size, clean.format) == ("RGB", (8, 4), fmt)
        assert_close(clean.getpixel((0, 0)), RED)

    def test_mpo_is_accepted_as_jpeg(self):
        frame = Image.new("RGB", (8, 8), RED)
        data = encode(frame, "MPO", save_all=True, append_images=[Image.new("RGB", (8, 8), GREEN)])
        assert Image.open(BytesIO(data)).format == "MPO"

        clean = process_image_upload(data)

        assert clean.format == "JPEG"
        assert_close(clean.getpixel((0, 0)), RED)

    def test_largest_allowed_side_is_accepted(self):
        data = encode(Image.new("RGB", (MAX_IMAGE_DIMENSION, 1)), "PNG")
        assert process_image_upload(data).size == (MAX_IMAGE_DIMENSION, 1)


class TestRejectedImages:
    def test_too_large_file_is_rejected_before_opening(self, monkeypatch):
        monkeypatch.setattr(image_validation, "_open", lambda data: pytest.fail("file was opened"))
        with pytest.raises(ImageValidationError, match="too large"):
            process_image_upload(b"0" * (MAX_IMAGE_SIZE_BYTES + 1))

    @pytest.mark.parametrize("data", [
        b"just some plain text, not an image",
        b"%PDF-1.4 garbage",
        encode(Image.new("RGB", (2, 2)), "GIF"),
        encode(Image.new("RGB", (2, 2)), "BMP"),
    ])
    def test_renamed_file_of_another_type_is_rejected(self, data):
        with pytest.raises(ImageValidationError, match="not a valid JPEG or PNG"):
            process_image_upload(data)

    def test_empty_file_is_rejected(self):
        with pytest.raises(ImageValidationError, match="empty"):
            process_image_upload(b"")

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_truncated_file_is_rejected(self, fmt):
        data = encode(Image.effect_noise((64, 64), 50), fmt)
        with pytest.raises(ImageValidationError, match="corrupted"):
            process_image_upload(data[: len(data) // 2])

    @pytest.mark.parametrize("size", [(MAX_IMAGE_DIMENSION + 1, 1), (1, MAX_IMAGE_DIMENSION + 1)])
    def test_too_many_pixels_is_rejected_from_the_header(self, size, monkeypatch):
        monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", lambda self: pytest.fail("pixels were decoded"))
        with pytest.raises(ImageValidationError, match="pixels per side"):
            process_image_upload(png_header(*size))

    def test_decompression_bomb_is_rejected(self):
        with pytest.raises(ImageValidationError, match="too many pixels") as caught:
            process_image_upload(png_header(30000, 30000))
        assert isinstance(caught.value.__cause__, Image.DecompressionBombError)


class TestSentBytes:
    @pytest.mark.parametrize("fmt, extra", [
        ("JPEG", {"comment": b"patient name"}),
        ("PNG", {"pnginfo": "text"}),
    ])
    @pytest.mark.parametrize("validated", [True, False])
    def test_metadata_is_removed_and_rotation_kept(self, tagged, fmt, extra, validated):
        if fmt == "PNG":
            extra = {"pnginfo": PngImagePlugin.PngInfo()}
            extra["pnginfo"].add_text("Name", "patient name")
        source = Image.new("RGB", (32, 16), GREEN)
        source.paste(RED, (0, 0, 16, 16))
        data = encode(source, fmt, **tagged, **extra)
        original = Image.open(BytesIO(data))
        assert original.getexif().get_ifd(GPS_IFD) and original.info["icc_profile"]

        part, sent = sent_image(process_image_upload(data) if validated else original)
        sent.load()

        assert part.mime_type == f"image/{fmt.lower()}"
        assert not sent.getexif()
        assert not {"exif", "icc_profile", "comment", "Name"} & sent.info.keys()
        for marker in (b"patient name", b"Exif", b"eXIf", b"ICC_PROFILE", b"iCCP", b"tEXt"):
            assert marker not in part.data
        # The left half of the stored image is the top half when displayed.
        assert sent.size == (16, 32)
        assert_close(sent.getpixel((8, 4)), RED)
        assert_close(sent.getpixel((8, 27)), GREEN)

    def test_jpeg_is_saved_at_quality_90(self):
        source = Image.effect_noise((32, 32), 50).convert("RGB")
        source.format = "JPEG"
        _, sent = sent_image(source)
        expected = Image.open(BytesIO(encode(source, "JPEG", quality=90)))
        assert sent.quantization == expected.quantization

    @pytest.mark.parametrize("image, expected", [
        (Image.new("RGBA", (4, 4), (0, 0, 0, 0)), WHITE),
        (Image.new("RGBA", (4, 4), (0, 0, 0, 128)), (127, 127, 127)),
        (Image.new("RGBA", (4, 4), RED + (255,)), RED),
        (Image.new("LA", (4, 4), (0, 0)), WHITE),
        (Image.new("RGB", (4, 4), RED).convert("P"), RED),
        (Image.new("CMYK", (4, 4), (0, 255, 255, 0)), RED),
        (Image.new("I;16", (4, 4), 0x8000), (128, 128, 128)),
        (Image.new("I", (4, 4), 0x8000), (128, 128, 128)),
        (Image.new("L", (4, 4), 90), (90, 90, 90)),
        (Image.new("1", (4, 4), 1), WHITE),
    ], ids=["RGBA", "RGBA-half", "RGBA-opaque", "LA", "P", "CMYK", "I;16", "I", "L", "1"])
    @pytest.mark.parametrize("fmt", ["JPEG", None])
    def test_image_part_handles_any_mode(self, image, expected, fmt):
        image = image.copy()
        image.format = fmt
        _, sent = sent_image(image)
        assert (sent.mode, sent.size) == ("RGB", (4, 4))
        assert_close(sent.getpixel((0, 0)), expected)

    @pytest.mark.parametrize("make", [
        lambda: encode(Image.new("RGBA", (4, 4), (0, 0, 0, 0)), "PNG"),
        lambda: encode(Image.new("LA", (4, 4), (0, 0)), "PNG"),
        lambda: encode(Image.new("P", (4, 4), 0), "PNG", transparency=0),
        lambda: encode(Image.new("RGB", (4, 4), (0, 0, 0)), "PNG", transparency=(0, 0, 0)),
    ], ids=["RGBA", "LA", "P", "RGB"])
    @pytest.mark.parametrize("validated", [True, False])
    def test_transparency_becomes_white(self, make, validated):
        data = make()
        _, sent = sent_image(process_image_upload(data) if validated else Image.open(BytesIO(data)))
        assert sent.getpixel((0, 0)) == WHITE

    def test_16_bit_png_is_scaled(self):
        clean = process_image_upload(encode(Image.new("I;16", (4, 4), 0x4000), "PNG"))
        assert_close(clean.getpixel((0, 0)), (64, 64, 64))


class TestColorProfiles:
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_colors_are_converted_to_srgb(self, fmt):
        clean = process_image_upload(encode(Image.new("RGB", (8, 8), RED), fmt, icc_profile=swapped_profile()))

        assert (clean.mode, clean.format, clean.info) == ("RGB", fmt, {})
        assert_close(clean.getpixel((0, 0)), GREEN)

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    @pytest.mark.parametrize("mode, color, profile", [
        ("RGB", (200, 100, 50), b"not a profile"),
        ("RGB", (200, 100, 50), swapped_profile()[:200]),
        ("L", 90, swapped_profile()),
    ], ids=["garbage", "truncated", "wrong-mode"])
    def test_unusable_profile_leaves_pixels_unchanged(self, fmt, mode, color, profile):
        source = Image.new(mode, (8, 8), color)
        data = encode(source, fmt, icc_profile=profile)
        assert Image.open(BytesIO(data)).info["icc_profile"] == profile

        clean = process_image_upload(data)

        assert (clean.mode, clean.format, clean.info) == ("RGB", fmt, {})
        assert clean.tobytes() == process_image_upload(encode(source, fmt)).tobytes()

    @pytest.mark.parametrize("image, options, expected", [
        (Image.new("RGBA", (4, 4), RED + (255,)), {}, GREEN),
        (Image.new("RGBA", (4, 4), RED + (128,)), {}, (127, 255, 127)),
        (Image.new("RGBA", (4, 4), RED + (0,)), {}, WHITE),
        (Image.new("RGB", (4, 4), RED), {"transparency": RED}, WHITE),
        (Image.new("RGB", (4, 4), RED).quantize(), {}, GREEN),
        (Image.new("RGB", (4, 4), RED).quantize(), {"transparency": bytes([128])}, (127, 255, 127)),
    ], ids=["RGBA-opaque", "RGBA-half", "RGBA-clear", "RGB-key", "P", "P-half"])
    def test_transparent_and_palette_images_are_converted(self, image, options, expected):
        clean = process_image_upload(encode(image, "PNG", icc_profile=swapped_profile(), **options))

        assert (clean.mode, clean.info) == ("RGB", {})
        assert_close(clean.getpixel((0, 0)), expected)


class TestChatView:
    BAD = ("photo.png", b"not an image", "image/png")

    @pytest.fixture
    def llm_images(self, monkeypatch):
        """Record the image given to the LLM for each request."""
        images = []

        def fake_llm(prompt, messages, image=None, stream=False):
            images.append(image)
            return "Test reply"

        monkeypatch.setattr("controllers.chat_controller.get_llm_response", fake_llm)
        return images

    @pytest.fixture
    def app(self, tmp_path, monkeypatch, llm_images):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
        next(b for b in app.button if "Guest" in b.label).click().run()
        return app

    def upload(self, app, fmt):
        data = encode(Image.new("RGB", (8, 8), RED), fmt)
        return app.file_uploader[0].set_value((f"photo.{fmt.lower()}", data, f"image/{fmt.lower()}"))

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
    def test_upload_reaches_gemini_as_its_source_type(self, app, llm_images, fmt):
        self.upload(app, fmt).run()
        app.chat_input[0].set_value("What is this rash?").run()

        assert not app.exception and not app.error
        image, = llm_images
        assert _image_part(image).inline_data.mime_type == f"image/{fmt.lower()}"

    def test_rejected_image_is_detached_from_the_next_message(self, app, llm_images):
        app.file_uploader[0].set_value(self.BAD).run()

        assert not app.exception
        assert sum("not a valid JPEG or PNG" in e.value for e in app.error) == 1
        assert not app.file_uploader[0].value

        app.chat_input[0].set_value("I have a cough").run()
        assert llm_images == [None]
        assert not app.error

    @pytest.mark.parametrize("retry", [False, True])
    def test_nothing_is_sent_or_counted_with_a_rejected_image(self, app, llm_images, monkeypatch, retry):
        if retry:
            app.chat_input[0].set_value("I have a cough").run()
        sent, saved = len(llm_images), list(app.session_state["messages"])
        checks = []
        limiter = rate_limit.get_limiter()
        check = limiter.check
        monkeypatch.setattr(limiter, "check", lambda key: checks.append(key) or check(key))

        app.file_uploader[0].set_value(self.BAD)
        if retry:
            next(b for b in app.button if "↺" in b.label).click().run()
        else:
            app.chat_input[0].set_value("I have chest pain").run()

        assert not app.exception
        assert any("not a valid JPEG or PNG" in e.value for e in app.error)
        assert len(llm_images) == sent and checks == []
        assert app.session_state["messages"] == saved
        if not retry:
            assert any("EMERGENCY" in e.value for e in app.error)
            assert [c.value for c in app.code] == ["I have chest pain"]

        app.chat_input[0].set_value("I have a fever").run()
        assert llm_images[sent:] == [None] and len(checks) == 1

    def test_upload_is_decoded_once_until_it_changes(self, app, monkeypatch):
        decoded = []

        def counting(data):
            decoded.append(data)
            return process_image_upload(data)

        monkeypatch.setattr("views.chat_view.process_image_upload", counting)
        self.upload(app, "PNG").run()
        app.run()
        app.chat_input[0].set_value("What is this rash?").run()
        assert len(decoded) == 1

        self.upload(app, "JPEG").run()
        assert len(decoded) == 2
        assert app.session_state["chat_image"][1].format == "JPEG"

        app.file_uploader[0].set_value(None).run()
        assert "chat_image" not in app.session_state

    @pytest.mark.parametrize("action", ["new", "switch", "delete"])
    def test_image_does_not_follow_the_user_to_another_chat(self, app, llm_images, action):
        app.chat_input[0].set_value("First question").run()
        first_id = app.session_state["chat_sessions"]["active_id"]
        app.sidebar.button[0].click().run()  # ➕ New Chat
        app.chat_input[0].set_value("Second question").run()
        self.upload(app, "PNG").run()
        assert app.file_uploader[0].value and "chat_image" in app.session_state

        if action == "new":
            app.sidebar.button[0].click().run()
        elif action == "switch":
            app.sidebar.selectbox[0].set_value(first_id).run()
        else:
            app.button(key="delete_chat").click().run()
            next(b for b in app.button if b.label == "Yes, Delete Chat").click().run()

        assert not app.exception
        assert not app.file_uploader[0].value and "chat_image" not in app.session_state
        app.chat_input[0].set_value("I have a cough").run()
        assert llm_images[-1] is None
