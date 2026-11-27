"""Fetch the Picciotto yarn data and export the two columns used in the analysis."""

import argparse
import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen


UPSTREAM = (
    "https://raw.githubusercontent.com/Auburngrads/SMRD/"
    "c54fa017afca7f20255291c6363194673bc2435a/data/piccioto.RData"
)
RDATA_SHA256 = "93a0186d233411762335882095b495252fb72eb482ff6b630208c73cc92b1f4c"
CSV_SHA256 = "454e2b45f776c9a371c1ede860888cf62bacbc1a0d927363c30758b597e38b36"


def as_csv(raw):
    """Read the two integer columns from the specified SMRD data release."""
    if hashlib.sha256(raw).hexdigest() != RDATA_SHA256:
        raise ValueError("Source does not match the published SMRD file (SHA-256).")
    # R stores the two columns as consecutive XDR integer vectors, each of length 797.
    payload = gzip.decompress(raw)
    vector_header = struct.pack(">ii", 13, 797)
    if payload.count(vector_header) != 2:
        raise ValueError("Expected two integer columns in the SMRD file.")
    first = payload.index(vector_header)
    second = payload.index(vector_header, first + len(vector_header))
    columns = [struct.unpack_from(">797i", payload, i + len(vector_header)) for i in (first, second)]
    rows = ["inches,kilocycles", *(f"{length},{time}" for length, time in zip(*columns))]
    output = ("\n".join(rows) + "\n").encode("ascii")
    if hashlib.sha256(output).hexdigest() != CSV_SHA256:
        raise ValueError("Converted data do not match the analysis input (SHA-256).")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local copy of the pinned piccioto.RData.")
    parser.add_argument("--output", type=Path, default=Path("data/piccioto.csv"))
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(UPSTREAM, timeout=45) as response:
            raw = response.read()
    output = as_csv(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    print(f"Wrote 797 records to {args.output}.")


if __name__ == "__main__":
    main()
