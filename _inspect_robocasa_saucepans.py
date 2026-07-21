from pathlib import Path
import os
import xml.etree.ElementTree as ET


root = Path(os.environ["TEMP"]) / "robocasa_saucepan_candidates"
for directory in sorted(root.glob("Saucepan*")):
    pot_root = ET.parse(directory / "model.xml").getroot()
    lid_root = ET.parse(directory / f"{directory.name}_Lid/model.xml").getroot()
    pot_bbox = pot_root.find(".//geom[@name='reg_bbox']")
    lid_bbox = lid_root.find(".//geom[@name='reg_bbox']")
    print(
        directory.name,
        "pot_half=", pot_bbox.attrib["size"],
        "lid_half=", lid_bbox.attrib["size"],
    )
