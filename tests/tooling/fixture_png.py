"""Small, decodable PNG files with distinct, reproducible contents."""

from io import BytesIO

from PIL import Image, PngImagePlugin


def fixture_png(marker: bytes) -> bytes:
    """Label a single pixel so byte comparisons also detect swapped files."""
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("fixture", marker.hex())
    with BytesIO() as buffer, Image.new("RGB", (1, 1)) as image:
        image.save(buffer, "PNG", pnginfo=metadata)
        return buffer.getvalue()
