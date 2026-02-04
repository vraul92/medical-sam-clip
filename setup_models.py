"""
Setup script to download pretrained models
Run once: python setup_models.py
"""

import os
import urllib.request
from tqdm import tqdm


def download_with_progress(url, destination):
    """Download file with progress bar."""
    
    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=destination) as t:
        urllib.request.urlretrieve(url, filename=destination, reporthook=t.update_to)


def setup_models():
    """Download all required model checkpoints."""
    
    os.makedirs("checkpoints", exist_ok=True)
    
    models = {
        "SAM ViT-H": {
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
            "path": "checkpoints/sam_vit_h_4b8939.pth",
            "size": "2.4 GB"
        },
        "SAM ViT-L (optional, smaller)": {
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
            "path": "checkpoints/sam_vit_l_0b3195.pth",
            "size": "1.2 GB"
        }
    }
    
    print("🏥 Medical SAM-CLIP - Model Setup")
    print("=" * 50)
    
    for name, info in models.items():
        if os.path.exists(info["path"]):
            print(f"✅ {name} already exists")
        else:
            print(f"\n📥 Downloading {name} ({info['size']})...")
            print(f"   URL: {info['url']}")
            try:
                download_with_progress(info["url"], info["path"])
                print(f"✅ Downloaded successfully")
            except Exception as e:
                print(f"❌ Error downloading {name}: {str(e)}")
                print(f"   Please download manually from: {info['url']}")
    
    print("\n" + "=" * 50)
    print("🎉 Setup complete!")
    print("\nNext steps:")
    print("   python app.py")
    print("   # Then open http://localhost:7860 in your browser")


if __name__ == "__main__":
    setup_models()
