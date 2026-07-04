import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from garbage_classifier.config import reset_registry, get_registry
reset_registry()
r = get_registry()
print(f"registry loaded: {r.is_loaded()}, num_fine={r.num_fine}")

from garbage_classifier.data.discovery import discover_classification_datasets
specs = discover_classification_datasets(r"c:\Users\admin\Desktop\project\datasets")
print(f"\ndiscovered classification datasets: {len(specs)}")
for spec in specs:
    print(f"  [{spec.name}] image_root={spec.image_root}")
    print(f"  mapping keys (first 5): {list(spec.mapping.keys())[:5]}")
    print(f"  image_root exists: {spec.image_root.exists()}")
    if spec.image_root.exists():
        children = list(spec.image_root.iterdir())[:10]
        print(f"  children (first 10): {[c.name for c in children]}")

# Also try the Mydata path directly
print("\n--- Trying Mydata path directly ---")
mydata_root = Path(r"c:\Users\admin\Desktop\project\datasets\data\Mydata\Mydata")
if mydata_root.exists():
    children = sorted(mydata_root.iterdir())[:20]
    print(f"Mydata root children: {[c.name for c in children]}")
    # Count total
    all_children = list(mydata_root.iterdir())
    print(f"Total folders: {len(all_children)}")
    # Check a sample folder
    if all_children:
        sample_folder = all_children[0]
        files = list(sample_folder.glob("*"))
        print(f"Sample folder {sample_folder.name}: {len(files)} files, first: {files[0].name if files else 'none'}")
else:
    print("Mydata root does NOT exist")
