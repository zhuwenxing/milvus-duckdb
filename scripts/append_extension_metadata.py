#!/usr/bin/env python3
"""Append DuckDB 2.0 extension metadata footer to a compiled cdylib."""

import argparse
import shutil


def start_signature() -> bytes:
    encoded = b""
    encoded += (0).to_bytes(1, byteorder="big")
    encoded += (147).to_bytes(1, byteorder="big")
    encoded += (4).to_bytes(1, byteorder="big")
    encoded += (16).to_bytes(1, byteorder="big")
    encoded += b"duckdb_signature"
    encoded += (128).to_bytes(1, byteorder="big")
    encoded += (4).to_bytes(1, byteorder="big")
    return encoded


def padded_byte_string(value: str) -> bytes:
    raw = value.encode("ascii")
    if len(raw) > 32:
        raise ValueError(f"metadata field too long ({len(raw)} > 32): {value!r}")
    return raw + b"\x00" * (32 - len(raw))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append DuckDB extension metadata footer to a shared library"
    )
    parser.add_argument("-l", "--library-file", required=True)
    parser.add_argument("-n", "--extension-name", required=True)
    parser.add_argument("-o", "--out-file", default="")
    parser.add_argument("-p", "--duckdb-platform", required=True)
    parser.add_argument("-dv", "--duckdb-version", required=True)
    parser.add_argument("-ev", "--extension-version", required=True)
    parser.add_argument("--abi-type", default="C_STRUCT_UNSTABLE")
    args = parser.parse_args()

    out_file = args.out_file or f"{args.extension_name}.duckdb_extension"
    tmp_file = f"{out_file}.tmp"
    shutil.copyfile(args.library_file, tmp_file)

    with open(tmp_file, "ab") as f:
        f.write(start_signature())
        f.write(padded_byte_string(""))
        f.write(padded_byte_string(""))
        f.write(padded_byte_string(""))
        f.write(padded_byte_string(args.abi_type))
        f.write(padded_byte_string(args.extension_version))
        f.write(padded_byte_string(args.duckdb_version))
        f.write(padded_byte_string(args.duckdb_platform))
        f.write(padded_byte_string("4"))
        f.write(b"\x00" * 256)

    shutil.move(tmp_file, out_file)
    print(f"Wrote DuckDB extension: {out_file} ({args.duckdb_platform}, {args.duckdb_version}, {args.abi_type})")


if __name__ == "__main__":
    main()
