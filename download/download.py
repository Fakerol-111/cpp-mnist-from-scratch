import os
import gzip
import shutil
import requests

BASE_URLS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "http://yann.lecun.com/exdb/mnist/"
]
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]


def is_gzip_file(path):
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def download_file(filename, filepath):
    last_error = None
    for base_url in BASE_URLS:
        url = base_url + filename
        try:
            print(f"Downloading {filename} from {base_url}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            with open(filepath, "wb") as f:
                f.write(response.content)

            if not is_gzip_file(filepath):
                head = response.content[:32]
                if os.path.exists(filepath):
                    os.remove(filepath)
                raise ValueError(f"Downloaded content is not gzip, first bytes: {head!r}")

            return
        except Exception as e:
            last_error = e
            print(f"Failed from {base_url}: {e}")

    raise RuntimeError(f"Failed to download {filename} from all mirrors. Last error: {last_error}")

def download_and_unzip():
    if not os.path.exists("mnist_data"):
        os.makedirs("mnist_data")
    
    for filename in FILES:
        filepath = os.path.join("mnist_data", filename)
        if (not os.path.exists(filepath)) or (not is_gzip_file(filepath)):
            if os.path.exists(filepath):
                print(f"Existing file {filename} is invalid, re-downloading...")
                os.remove(filepath)
            download_file(filename, filepath)
        
        # 解压
        output_path = filepath[:-3] # 去掉 .gz
        if not os.path.exists(output_path):
            print(f"Unzipping {filename}...")
            with gzip.open(filepath, 'rb') as f_in:
                with open(output_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)

download_and_unzip()