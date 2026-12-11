"""Print the JSON header of a safetensors file, for use with jq.

Usage:
    python3 tools/st_header.py data/gates.safetensors | jq 'map_values(.shape?)'

Format: 8 little-endian bytes with the header length, then the JSON header
(name -> dtype, shape, data_offsets), then the data. Only the header is read.
No dependencies beyond the standard library.
"""
import json
import struct
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
with open(sys.argv[1], "rb") as f:
    (length,) = struct.unpack("<Q", f.read(8))
    print(json.dumps(json.loads(f.read(length))))
