"""Stampa l'header JSON di un file safetensors, da usare con jq.

Uso:
    python3 tools/inspect.py data/gates.safetensors | jq 'map_values(.shape?)'

Il formato: 8 byte little-endian con la lunghezza dell'header, poi l'header
JSON (nome -> dtype, shape, data_offsets), poi i dati. Legge solo l'header.
Nessuna dipendenza oltre la libreria standard.
"""
import json
import struct
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
with open(sys.argv[1], "rb") as f:
    (length,) = struct.unpack("<Q", f.read(8))
    print(json.dumps(json.loads(f.read(length))))
