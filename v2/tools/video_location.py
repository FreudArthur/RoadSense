"""
Where were the videos filmed? Prints the GPS position that the phone wrote in each video, if there is one.

Run from the RoadSense folder:
    python v2/tools/video_location.py asphalt sable potholes

The positions stay on your screen: nothing is saved or sent. Do not publish them.
"""

import re
import sys
from pathlib import Path

# Phones store the position as text, for example +06.4482+002.3556/
POSITION = re.compile(rb'([+-]\d{2}\.\d{3,})([+-]\d{3}\.\d{3,})')


def find_position(video):
    """(latitude, longitude) of an MP4 file, or None. Reads only the description blocks, not the images."""
    with open(video, 'rb') as f:
        end = video.stat().st_size
        while f.tell() < end:
            start = f.tell()
            header = f.read(8)
            if len(header) < 8:
                return None
            size, kind = int.from_bytes(header[:4], 'big'), header[4:]
            if size == 1:                                    # large block: the real size is in the next 8 bytes
                size = int.from_bytes(f.read(8), 'big')
            elif size == 0:                                  # last block: goes to the end of the file
                size = end - start
            if size < 8:
                return None
            if kind in (b'moov', b'udta', b'meta'):
                match = POSITION.search(f.read(start + size - f.tell()))
                if match:
                    return float(match[1]), float(match[2])
            f.seek(start + size)
    return None


for folder in sys.argv[1:] or ['.']:
    for video in sorted(Path(folder).glob('*.mp4')):
        position = find_position(video)
        print(f'{video.name:28}', f'{position[0]:.4f}, {position[1]:.4f}' if position else 'no position saved')
