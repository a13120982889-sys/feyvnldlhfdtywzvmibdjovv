from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from map_title_match import MapTitleReader, OCRLine, register_cw_minimap


class ScreenshotTextReader(MapTitleReader):
    def __init__(self, *lines):
        super().__init__()
        self.lines = tuple(OCRLine(line, .94) for line in lines)

    def read(self, frame):
        return self.lines

    def _read_small_title(self, tight, padded):
        return ()


class NumberedMinimapTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.catalog = {}
        self.images = {}
        for index, roman in enumerate(("I", "II", "III")):
            rng = np.random.default_rng(5721 + index)
            width, height = ((108, 98), (125, 119), (108, 91))[index]
            blocks = rng.integers(15, 180, (11, 12, 3), dtype=np.uint8)
            texture = cv2.resize(blocks, (width, height), interpolation=cv2.INTER_LINEAR)
            artwork = cv2.cvtColor(texture, cv2.COLOR_BGR2BGRA)
            asset = Path(temp.name) / f"map-{roman}.png"
            asset.write_bytes(cv2.imencode(".png", artwork)[1].tobytes())
            name = f"Excavation Site {roman}"
            map_id = f"01000413{index}"
            self.catalog[f"[{map_id}] {name}"] = {
                "cw_map_id": map_id, "cw_map_name": name, "cw_area": "Victoria Road", "cw_minimap_path": asset,
            }
            self.images[map_id] = texture

    def frame(self, map_id):
        frame = np.full((768, 1366, 3), 47, np.uint8)
        if map_id:
            artwork = self.images[map_id]
            height, width = artwork.shape[:2]
            frame[72:72 + height, 26:26 + width] = artwork
            cv2.circle(frame, (62, 110), 3, (0, 220, 255), -1)
        return frame

    def test_numbered_map_uses_unique_canvas_when_roman_glyphs_are_collapsed(self):
        reader = ScreenshotTextReader("Victoria Road", "ExcavationSiteIl")
        for map_id in self.images:
            with self.subTest(map_id=map_id):
                result = reader.match(self.frame(map_id), self.catalog)
                self.assertEqual(result.map_id, map_id)
                self.assertEqual(result.reason, "minimap_confirmed")

    def test_clear_canvas_corrects_a_number_that_ocr_got_wrong(self):
        reader = ScreenshotTextReader("Victoria Road", "Excavation Site I")
        self.assertEqual(reader.match(self.frame("010004132"), self.catalog).map_id, "010004132")

    def test_tied_artwork_missing_rival_or_absent_canvas_never_guesses_number(self):
        reader = ScreenshotTextReader("Victoria Road", "ExcavationSitel")
        self.assertIsNone(reader.match(self.frame(None), self.catalog).map_id)
        first, second, third = self.catalog.values()
        first["cw_minimap_path"] = third["cw_minimap_path"]
        self.assertIsNone(reader.match(self.frame("010004132"), self.catalog).map_id)
        first["cw_minimap_path"] = second["cw_minimap_path"].with_name("missing.png")
        self.assertIsNone(reader.match(self.frame("010004132"), self.catalog).map_id)

    def test_numbered_canvas_fallback_requires_both_area_and_family_text(self):
        frame = self.frame("010004132")
        captures = (("Victoria Road",), ("ExcavationSiteIll",), ("Deep Passage", "ExcavationSiteIll"))
        for lines in captures:
            with self.subTest(lines=lines):
                self.assertIsNone(ScreenshotTextReader(*lines).match(frame, self.catalog).map_id)

    def test_registration_is_in_route_capture_resolution(self):
        frame = self.frame("010004132")
        frame = cv2.resize(frame, (2732, 1536), interpolation=cv2.INTER_NEAREST)
        asset = next(entry["cw_minimap_path"] for entry in self.catalog.values() if entry["cw_map_id"] == "010004132")
        result = register_cw_minimap(frame, asset)
        self.assertIsNotNone(result)
        self.assertEqual((result.x, result.y, result.width, result.height), (26, 72, 108, 91))

    def test_wide_minimap_registration_includes_the_right_edge(self):
        seed = np.random.default_rng(3066).integers(18, 156, (10, 31, 3), dtype=np.uint8)
        artwork = cv2.resize(seed, (266, 66), interpolation=cv2.INTER_LINEAR)
        asset = next(iter(self.catalog.values()))["cw_minimap_path"].with_name("subway.png")
        asset.write_bytes(cv2.imencode(".png", cv2.cvtColor(artwork, cv2.COLOR_BGR2BGRA))[1].tobytes())
        frame = self.frame(None)
        frame[93:159, 22:288] = artwork
        cv2.circle(frame, (273, 137), 3, (0, 220, 255), -1)

        result = register_cw_minimap(frame, asset)

        self.assertIsNotNone(result)
        self.assertEqual((result.x, result.y, result.width, result.height), (22, 93, 266, 66))

    def test_route_registration_rejects_an_indistinguishable_alternate(self):
        frame = self.frame("010004132")
        first, second, target = [entry["cw_minimap_path"] for entry in self.catalog.values()]
        self.assertIsNotNone(register_cw_minimap(frame, target, alternate_assets=(first, second)))
        sibling = target.with_name("identical.png")
        sibling.write_bytes(target.read_bytes())
        self.assertIsNone(register_cw_minimap(frame, target, alternate_assets=(sibling,)))
