
from pathlib import Path
import SimpleITK as sitk
import yaml
import xml.etree.ElementTree as ET

CASE_DIR = Path(
    r"C:\repos\2027\cobra_challenge"
    r"\COBRA2026_Train\A\A002"
)

print("\n========== MHA IMAGE INFORMATION ==========\n")

for path in sorted(CASE_DIR.glob("*.mha")):

    image = sitk.ReadImage(str(path))

    print("\n" + "=" * 55)
    print("File:", path.name)
    print("Dimensions:", image.GetDimension())
    print("Size:", image.GetSize())
    print("Spacing:", image.GetSpacing())
    print("Origin:", image.GetOrigin())
    print("Direction:", image.GetDirection())
    print("Pixel type:", image.GetPixelIDTypeAsString())
    print("Components:", image.GetNumberOfComponentsPerPixel())

print("\nInspection completed.")

print("\n========== METADATA YAML ==========\n")

metadata_file = CASE_DIR / "metadata.yaml"

with open(metadata_file, "r", encoding="utf-8") as f:
    metadata = yaml.safe_load(f)

print(yaml.safe_dump(metadata, sort_keys=False))


print("\n========== RECONSTRUCTION YAML ==========\n")

reconstruction_file = CASE_DIR / "reconstruction.yaml"

with open(reconstruction_file, "r", encoding="utf-8") as f:
    reconstruction = yaml.safe_load(f)

print(yaml.safe_dump(reconstruction, sort_keys=False))


print("\n========== GEOMETRY XML ==========\n")

xml_file = CASE_DIR / "geometry.xml"

tree = ET.parse(xml_file)
root = tree.getroot()

print("Root tag:", root.tag)
print("Root attributes:", root.attrib)
print("Number of direct children:", len(root))

for child in list(root)[:10]:
    print("\nTag:", child.tag)
    print("Attributes:", child.attrib)
    if child.text and child.text.strip():
        print("Text:", child.text.strip()[:200])

print("\nInspection completed.")
