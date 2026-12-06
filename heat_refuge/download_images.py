"""Download the 451 dataset photos from their original sources into images/.

The photos are not stored in this repository because each keeps its own
licence (see data/images.csv for licence, attribution and source page).

    python -m heat_refuge.download_images
"""
import ssl
import time
import urllib.request

import certifi
import pandas as pd

from .config import DATA, ROOT

HEADERS = {'User-Agent': 'HeatRefugeLab/1.0 (academic dataset download)'}
# certifi's CA bundle avoids failures on systems with an outdated certificate store.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def main():
    images = pd.read_csv(DATA / 'images.csv')
    failed = 0
    for n, row in enumerate(images.itertuples(), start=1):
        target = ROOT / row.image_path
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            request = urllib.request.Request(row.image_url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                target.write_bytes(response.read())
        except OSError as error:
            failed += 1
            print(f'could not download {row.image_id}: {error}')
        if n % 25 == 0:
            print(f'{n}/{len(images)}', flush=True)
        time.sleep(0.2)  # be polite to the image hosts
    print(f'done; {failed} failed' if failed else 'done')


if __name__ == '__main__':
    main()
