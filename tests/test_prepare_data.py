"""Conversion des annotations VisDrone vers le format YOLO."""

from PIL import Image

from prepare_data import convert_split


def test_convert_split(tmp_path):
    split = tmp_path / "split"
    (split / "images").mkdir(parents=True)
    (split / "annotations").mkdir()
    Image.new("RGB", (200, 100)).save(split / "images" / "a.jpg")
    (split / "annotations" / "a.txt").write_text(
        "10,20,40,30,1,4,0,0\n"   # car (catégorie 4) -> classe YOLO 3, gardée
        "0,0,50,50,0,0,0,0\n"     # région ignorée (0) -> écartée
        "5,5,10,10,1,11,0,0\n"    # others (11) -> écartée
        "5,5,0,10,1,1,0,0,\n"     # largeur nulle -> écartée
    )
    stats = convert_split(split)
    assert stats == {"images": 1, "objets_gardes": 1, "objets_ecartes": 3}
    c, xc, yc, w, h = (split / "labels" / "a.txt").read_text().split()
    assert c == "3"
    assert float(xc) == (10 + 20) / 200 and float(yc) == (20 + 15) / 100
    assert float(w) == 40 / 200 and float(h) == 30 / 100
