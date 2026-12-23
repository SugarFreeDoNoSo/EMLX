"""Read-only diagnostic for trusted, locally built wheels. Never extract or rewrite."""
import hashlib
import json
import sys
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def delta(a, b):
    if a == b:
        return None
    offsets = [i for i, (x, y) in enumerate(zip_longest(a, b)) if x != y]
    return dict(first=offsets[0], last=offsets[-1], count=len(offsets),
                sample=offsets[:16])


def debug_entry(pe, item):
    info = item.struct
    raw = pe.__data__[info.PointerToRawData:info.PointerToRawData+info.SizeOfData]
    return dict(type=info.Type, timestamp=info.TimeDateStamp, size=len(raw),
                sha256=digest(raw), rsds=raw[4:24].hex() if raw.startswith(b"RSDS") else None)


def pe_info(data):
    import pefile
    with pefile.PE(data=data, fast_load=True) as pe:
        pe.parse_data_directories(directories=[0, 6])
        header = pe.FILE_HEADER
        exports = getattr(pe, "DIRECTORY_ENTRY_EXPORT", None)
        return dict(machine=header.Machine, coff_timestamp=header.TimeDateStamp,
                    coff_offset=header.get_field_absolute_offset("TimeDateStamp"),
                    checksum=pe.OPTIONAL_HEADER.CheckSum,
                    export_timestamp=exports.struct.TimeDateStamp if exports else None,
                    debug=[debug_entry(pe, item) for item in getattr(pe, "DIRECTORY_ENTRY_DEBUG", [])],
                    sections=[(s.Name.rstrip(b"\0").decode("ascii", "replace"),
                               digest(s.get_data())) for s in pe.sections])


def member(archive, item):
    if item is None:
        return None, None
    raw = archive.read(item)
    record = dict(name=item.filename, sha256=digest(raw), size=len(raw),
                  compressed=item.compress_size, method=item.compress_type,
                  crc=item.CRC, time=item.date_time, offset=item.header_offset,
                  extra=digest(item.extra), comment=digest(item.comment),
                  flags=item.flag_bits, attributes=item.external_attr)
    if item.filename.endswith(".pyd"):
        record["pe"] = pe_info(raw)
    return record, raw


def members(left, right):
    with ZipFile(left) as a, ZipFile(right) as b:
        for x, y in zip_longest(a.infolist(), b.infolist()):
            one, first = member(a, x)
            two, second = member(b, y)
            if one != two:
                yield dict(left=one, right=two, content_delta=delta(first or b"", second or b""))
            elif one and "pe" in one:
                yield dict(identical_native=one)


def compare(left, right):
    a, b = left.read_bytes(), right.read_bytes()
    report = dict(left=digest(a), right=digest(b), identical=a == b,
                  archive_delta=delta(a, b), members=list(members(left, right)))
    print(json.dumps(report, sort_keys=True))
    return a == b


if __name__ == "__main__":
    first, second = map(Path, sys.argv[1:])
    sys.exit(0 if compare(first, second) else 1)
