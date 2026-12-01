"""reader.py: the pieces that are pure logic (no model weights needed)."""
import math
import os

import PIL.Image
import pytest

import reader
from dot_pattern_utils import TARGET_CELL_PX, TILE_SIZE


def cell(cx, cy, w=20, h=30, conf=0.9):
    return {'cx': cx, 'cy': cy, 'w': w, 'h': h, 'conf': conf}


def test_bits_to_braille_uses_dot_1_as_the_lowest_bit():
    assert reader.bits_to_braille('100000') == '⠁'
    assert reader.bits_to_braille('000001') == '⠠'
    assert reader.bits_to_braille('111111') == '⠿'
    assert reader.bits_to_braille('000000') == '⠀'


def test_dedupe_keeps_the_more_confident_of_two_overlapping_detections():
    a, b, far = cell(100, 100, conf=0.4), cell(102, 101, conf=0.8), cell(300, 100)
    kept = reader._dedupe_cells([a, b, far])
    assert b in kept and far in kept and a not in kept


class OneClassModel:
    names = {0: 'cell'}


def test_a_single_class_detector_gives_a_blank_placeholder_pattern():
    assert reader.yolo_class_to_bits6(OneClassModel(), 0) == '000000'


def test_too_few_detections_means_no_tile_size_can_be_chosen(monkeypatch):
    monkeypatch.setattr(reader, 'run_detection_tiled', lambda *a: [cell(1, 1), cell(2, 2)])
    assert reader.detect_scale_normalized(PIL.Image.new('RGB', (10, 10)), None) == []


@pytest.mark.parametrize('cell_w, retiles', [(TARGET_CELL_PX, False),          # already at target density
                                             (TARGET_CELL_PX * 1.2, False),    # within 50%
                                             (TARGET_CELL_PX * 3, True),       # cells 3x too big
                                             (TARGET_CELL_PX * 0.4, True)])    # cells far too small
def test_tiles_are_refined_only_when_the_cell_size_is_far_from_target(monkeypatch, cell_w, retiles):
    sizes = []

    def fake(img, model, max_det, native):
        sizes.append(native)
        return [cell(i * 30, 10, w=cell_w) for i in range(10)]

    monkeypatch.setattr(reader, 'run_detection_tiled', fake)
    reader.detect_scale_normalized(PIL.Image.new('RGB', (10, 10)), None)
    assert (len(sizes) == 2) == retiles
    if retiles:
        assert sizes[1] == round(cell_w * TILE_SIZE / TARGET_CELL_PX)


def test_the_tile_size_follows_the_box_width_the_detector_was_trained_to_see(monkeypatch):
    sizes = []

    def fake(img, model, max_det, native):
        sizes.append(native)
        return [cell(i * 90, 10, w=60) for i in range(10)]

    monkeypatch.setattr(reader, 'run_detection_tiled', fake)
    reader.detect_scale_normalized(PIL.Image.new('RGB', (10, 10)), None, target_cell_px=20)
    assert sizes == [TILE_SIZE, 1920]


class EmptyResults:
    boxes = None


def test_run_detection_calls_the_model_once_on_a_file_it_then_removes():
    seen = []

    def model(path, **kwargs):
        seen.append((path, os.path.exists(path)))
        return [EmptyResults()]

    assert reader.run_detection(PIL.Image.new('RGB', (10, 10)), model, 10) == []
    assert [existed for _, existed in seen] == [True]
    assert not os.path.exists(seen[0][0])


def test_an_image_smaller_than_its_tile_is_shrunk_onto_a_640_canvas(monkeypatch):
    shown = []

    def fake(img, model, max_det):
        shown.append((img.size, img.getpixel((0, 0)), img.getpixel((639, 639))))
        return [cell(100, 50, w=30, h=46)]

    monkeypatch.setattr(reader, 'run_detection', fake)
    image = PIL.Image.new('RGB', (1000, 500), (255, 0, 0))
    [found] = reader.run_detection_tiled(image, None, 10, 1280)   # half scale
    assert shown == [((640, 640), (255, 0, 0), reader.PAD_GREY)]
    assert (found['cx'], found['cy'], found['w'], found['h']) == (200, 100, 60, 92)


def test_an_image_that_fills_its_tile_is_passed_on_unscaled(monkeypatch):
    shown = []
    monkeypatch.setattr(reader, 'run_detection', lambda img, *a: shown.append(img.size) or [])
    reader.run_detection_tiled(PIL.Image.new('RGB', (640, 300)), None, 10, TILE_SIZE)
    assert shown == [(640, 300)]



@pytest.mark.parametrize('size, tile', [
    ((640, 300), TILE_SIZE),        # fills one tile
    ((300, 200), TILE_SIZE * 2),    # smaller than its tile
    ((1000, 600), TILE_SIZE),       # two tiles, the pair seen in the first
])
def test_residual_overlapping_detections_are_resolved(monkeypatch, size, tile):
    # IoU about 0.23: under the detector's and the tile merge's thresholds.
    results = [[cell(100, 100, w=40, h=60, conf=0.8), cell(125, 100, w=40, h=60, conf=0.3)]]
    monkeypatch.setattr(reader, 'run_detection', lambda *a: results.pop() if results else [])
    found = reader.run_detection_tiled(PIL.Image.new('RGB', size), None, 10, tile)
    assert [c['conf'] for c in found] == [0.8]


@pytest.mark.parametrize('degrees', [0, 8])
def test_the_cell_on_the_row_grid_beats_the_more_confident_one(degrees):
    t = math.radians(degrees)

    def at(x, conf):
        return cell(x * math.cos(t) - 100 * math.sin(t), x * math.sin(t) + 100 * math.cos(t),
                    w=40, h=60, conf=conf)

    neighbours = [at(x, 0.5) for x in (0, 50, 600, 650)]
    on_grid, off_grid = at(300, 0.3), at(315, 0.9)
    kept = reader.resolve_overlaps([*neighbours, on_grid, off_grid])
    assert len(kept) == 5 and on_grid in kept


def test_an_overlapping_pair_off_the_row_grid_is_left_alone():
    cells = [cell(x, 100, w=40, h=60, conf=0.5) for x in (0, 55, 260, 320)]
    cells += [cell(150, 100, w=40, h=60, conf=0.9), cell(165, 100, w=40, h=60, conf=0.2)]
    assert reader.resolve_overlaps(cells) == cells


def test_a_row_of_stacked_cells_has_no_grid_to_choose_by():
    stacked = [cell(0, y, w=40, h=60, conf=0.5) for y in (75, 130)]
    pair = [cell(150, 100, w=40, h=60, conf=0.9), cell(165, 100, w=40, h=60, conf=0.2)]
    assert reader.resolve_overlaps(stacked + pair) == stacked + pair
