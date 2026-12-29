# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import copy
import io
import random
import tempfile
from threading import Barrier
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from struct import calcsize, pack, pack_into
from unittest.mock import patch

from datashoal import ArrowIPC, Dataset, Parquet, hf_compat, load
from datashoal import _compact, _jit, arrow, parquet
from datashoal.arrow import _array, _arrow_values
from datashoal._mapped import MappedReader
from oracles import backends, python_oracles

# Independent PyArrow 26 fixtures. The Parquet has V2 pages, Snappy,
# dictionary indices and page CRCs; the IPC stream has two record batches.
PARQUET = "UEFSMRUEFRQVGBXzj8WuCzwVBBUAEgAACiQCAAAAzrEAAAAAFQYVChUKFc6U6asOTBUGFQIVBhUQFQQVABIcNgIoAs6xGAAREQAAAAMFAQMCFQQVIBUkFZ3k0aQHPBUEFQASAAAQPAEAAAAAAAAAAwAAAAAAAAAVBhUQFRAVsNjQwAhMFQoVBhUGFRAVBhUEEhwYCAMAAAAAAAAAGAgBAAAAAAAAABYGKAgDAAAAAAAAABgIAQAAAAAAAAAREQAAAAMGA3sAAQMCFQQZXDUAGAZzY2hlbWEVBAAVDCUCGAR0ZXh0JQBMHAAAADUCGANpZHMVAhUGTDwAAAA1BBgEbGlzdBUCABUEJQIYB2VsZW1lbnQAFgYZHBksJgAcFQwZNQAGEBkYBHRleHQVAhYGFpYBFpoBJkgmCBw2AigCzrEYABERABksFQQVABUCABUAFRAVAgA8FgQZBhkmAgQAAAAmABwVBBk1AAYQGTgDaWRzBGxpc3QHZWxlbWVudBUCFgoW7AEW8AEm7gEmogEcGAgDAAAAAAAAABgIAQAAAAAAAAAWBigIAwAAAAAAAAAYCAEAAAAAAAAAEREAGSwVBBUAFQIAFQAVEBUCADwpJgYEGUYCAgIEAAAAFoIDFgYmCBaKAwAoIHBhcnF1ZXQtY3BwLWFycm93IHZlcnNpb24gMjYuMC4xGSwcAAAcAAAARwEAAFBBUjE="
ZSTD_MULTI_FRAME = (
    "UEFSMRUAFSwVUCwVBBUAFQYVBgAAKLUv/SALWQAAAgAAAAQBKQAAAAAotS/9IAtZAAAAAAAqAAAAAAAAABUCGSxIBnNjaGVt"
    "YRUCABUEJQIYAmlkABYEGRwZHCYIHBUEGSUABhkYAmlkFQwWBBZOFnImCAAAFk4WBAAoCURhdGFTaG9hbABJAAAAUEFSMQ=="
)
GZIP_MULTI_MEMBER = (
    "UEFSMRUAFSwVbiwVBBUAFQYVBgAAH4sIAAAAAAAC/2NiYGBgYdQEkgwA7rIpwAsAAAAfiwgAAAAAAAL/Y2Bg0GKAAAByzzED"
    "CwAAABUCGSxIBnNjaGVtYRUCABUEJQIYAmlkABYEGRwZHCYIHBUEGSUABhkYAmlkFQQWBBZOFpABJggAABZOFgQAKAlEYXRh"
    "U2hvYWwASgAAAFBBUjE="
)
ARROW = "/////9gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAIAAAB4AAAABAAAAKD///8AAAEMFAAAABgAAAAEAAAAAQAAABAAAAADAAAAaWRzAJD////I////AAABAhAAAAAgAAAABAAAAAAAAAAEAAAAaXRlbQAAAAAIAAwACAAHAAgAAAAAAAABQAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABBRAAAAAcAAAABAAAAAAAAAAEAAAAdGV4dAAAAAAEAAQABAAAAAAAAAD/////+AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAUAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAjAAAABAAAAACAAAAAAAAAAAAAAAHAAAAAAAAAAAAAAABAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAYAAAAAAAAAAIAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAADAAAAAAAAAAwAAAAAAAAAAEAAAAAAAAAOAAAAAAAAAAYAAAAAAAAAAAAAAADAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAEAAAAAAAAABQAAAAAAAAAAAAAAAgAAAAIAAAAAAAAAzrEAAAAAAAAAAAAAAwAAAAMAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAD/////+AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAGAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAjAAAABAAAAABAAAAAAAAAAAAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAABAAAAAAAAABAAAAAAAAAACAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAADAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/////wAAAAA="
# PyArrow 26 write_table(max_chunksize=2) retains extra backing bytes in the first batch.
ARROW_WITH_PADDED_INTEGERS = (
    "/////3gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAEAAAAUAAAAEAAUAAgABgAHAAwA"
    "AAAQABAAAAAAAAECEAAAABwAAAAEAAAAAAAAAAIAAABpZAAACAAMAAgABwAIAAAAAAAAAUAAAAD/////iAAAABQAAAAAAAAA"
    "DAAWAAYABQAIAAwADAAAAAADBAAYAAAAGAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAPAAAABAAAAACAAAAAAAAAAAAAAACAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAQAAAAIAAAAAAAAAAAAAAAAAAAApAAAAAAAAACoAAAAAAAAA"
    "KwAAAAAAAAD/////iAAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAACAAAAAAAAAAAAAoAGAAMAAQACAAKAAAA"
    "PAAAABAAAAABAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAQAAAAEAAAAAAAAA"
    "AAAAAAAAAAArAAAAAAAAAP////8AAAAA"
)
ARROW_BIG_ENDIAN = (
    "/////4AAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAMAAgABAAIAAAACAAAAAEAAAABAAAAFAAAABAAFAAIAAYA"
    "BwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAABAAAAeAAAAAgADAAIAAcACAAAAAAAAAEgAAAAAAAAAP////+IAAAA"
    "FAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMEABgAAAAIAAAAAAAAAAAACgAYAAwABAAIAAoAAAA8AAAAEAAAAAIAAAAAAAAA"
    "AAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAABAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAEAAAEA"
    "/////wAAAAA="
)
ARROW_DUPLICATE_NAMES = (
    "/////+AAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAMAAAB4AAAAOAAAAAQAAACk////"
    "AAABAhAAAAAYAAAABAAAAAAAAAAGAAAAdW5pcXVlAACY////AAAAAUAAAADU////AAABAhAAAAAUAAAABAAAAAAAAAACAAAA"
    "aWQAAMT///8AAAABQAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAACAAAAaWQAAAgADAAIAAcA"
    "CAAAAAAAAAFAAAAAAAAAAP/////oAAAAFAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMEABgAAAAYAAAAAAAAAAAACgAYAAwA"
    "BAAIAAoAAAB8AAAAEAAAAAEAAAAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAA"
    "AAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAAAAAwAAAAEAAAAAAAAA"
    "AAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAMAAAAAAAAABwAAAAAAAAAJAAAAAAAAAP////8AAAAA"
)
ARROW_UNDERFILLED_NESTED_BATCH = (
    "/////9gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAEAAAAEAAAAqP///wAAAQwUAAAA"
    "GAAAAAQAAAABAAAAEAAAAAEAAAB4AAAA1P///9D///8AAAEMFAAAACAAAAAEAAAAAQAAACgAAAAEAAAAaXRlbQAAAAAEAAQA"
    "BAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAgAAAABAAAAAAAAAAEAAAAaXRlbQAAAAAIAAwACAAHAAgAAAAAAAAB"
    "QAAAAAAAAAD/////6AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAIAAAAAAAAAAAAAoAGAAMAAQACAAKAAAA"
    "fAAAABAAAAABAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAA"
    "CAAAAAAAAAAIAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAAAAAAAMAAAABAAAAAAAAAAAAAAAAAAAA"
    "AQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAQAAAAAAAAACAAAAAAAAAP/////oAAAA"
    "FAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMEABgAAAAYAAAAAAAAAAAACgAYAAwABAAIAAoAAAB8AAAAEAAAAAEAAAAAAAAA"
    "AAAAAAYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAA"
    "GAAAAAAAAAAAAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAACAAAAAAAAAP/////oAAAAFAAAAAAAAAAMABYABgAFAAgADAAMAAAA"
    "AAMEABgAAAAYAAAAAAAAAAAACgAYAAwABAAIAAoAAAB8AAAAEAAAAAEAAAAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAA"
    "CAAAAAAAAAAAAAAAAwAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAABAAAA"
    "AAAAAAEAAAACAAAAAAAAAP////8AAAAA"
)
ARROW_WITH_FLOATS = (
    "/////wgBAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAQAAACoAAAAYAAAADAAAAAEAAAA"
    "eP///wAAAQUQAAAAGAAAAAQAAAAAAAAABAAAAHRleHQAAAAAaP///6D///8AAAEDEAAAABgAAAAEAAAAAAAAAAYAAABkb3Vi"
    "bGUAANL///8AAAIAzP///wAAAQMQAAAAIAAAAAQAAAAAAAAABgAAAHNpbmdsZQAAAAAGAAgABgAGAAAAAAABABAAFAAIAAYA"
    "BwAMAAAAEAAQAAAAAAABAxAAAAAcAAAABAAAAAAAAAAEAAAAaGFsZgAAAAAEAAQABAAAAAAAAAD/////KAEAABQAAAAAAAAA"
    "DAAWAAYABQAIAAwADAAAAAADBAAYAAAAOAAAAAAAAAAAAAoAGAAMAAQACAAKAAAArAAAABAAAAABAAAAAAAAAAAAAAAJAAAA"
    "AAAAAAAAAAABAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAIAAAAAAAAABgAAAAAAAAA"
    "AAAAAAAAAAAYAAAAAAAAABAAAAAAAAAAKAAAAAAAAAAAAAAAAAAAACgAAAAAAAAACAAAAAAAAAAwAAAAAAAAAAQAAAAAAAAA"
    "AAAAAAQAAAABAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA"
    "AgAAAAAAAAAAAAA4AAAAAAAAwD8AAAAAAAAAAAAABEAAAAAAAAAMQAAAAAABAAAAYea1twAAAAD/////KAEAABQAAAAAAAAA"
    "DAAWAAYABQAIAAwADAAAAAADBAAYAAAAMAAAAAAAAAAAAAoAGAAMAAQACAAKAAAArAAAABAAAAABAAAAAAAAAAAAAAAJAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAIAAAAAAAAAAEAAAAAAAAAEAAAAAAAAAAEAAAAAAAAABgAAAAAAAAA"
    "AAAAAAAAAAAYAAAAAAAAAAgAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAACAAAAAAAAAAoAAAAAAAAAAMAAAAAAAAA"
    "AAAAAAQAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA"
    "ADgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADEAAAAAAAwAAAOa1twAAAAAA/////wAAAAA="
)
ARROW_WITH_NULL_UTF8 = (
    "/////6AAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAIAAABAAAAABAAAANj///8AAAEU"
    "EAAAABgAAAAEAAAAAAAAAAUAAABsYXJnZQAAAMj///8QABQACAAGAAcADAAAABAAEAAAAAAAAQUQAAAAHAAAAAQAAAAAAAAA"
    "BAAAAHRleHQAAAAABAAEAAQAAAAAAAAA/////9gAAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAGAAAAEgAAAAAAAAA"
    "AAAKABgADAAEAAgACgAAAHwAAAAQAAAAAgAAAAAAAAAAAAAABgAAAAAAAAAAAAAAAQAAAAAAAAAIAAAAAAAAAAwAAAAAAAAA"
    "GAAAAAAAAAACAAAAAAAAACAAAAAAAAAAAQAAAAAAAAAoAAAAAAAAABgAAAAAAAAAQAAAAAAAAAACAAAAAAAAAAAAAAACAAAA"
    "AgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAAAAAABAAAAAgAAAAAAAAD/YQAAAAAAAAIAAAAAAAAA"
    "AAAAAAAAAAABAAAAAAAAAAIAAAAAAAAA/2EAAAAAAAD/////AAAAAA=="
)
ARROW_WITH_BOOL_STRUCT = (
    "/////+gBAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAMAAACIAQAAPAAAAAQAAACU/v//"
    "AAABAhAAAAAcAAAABAAAAAAAAAACAAAAaWQAAAgADAAIAAcACAAAAAAAAAFAAAAAyP7//wAAAQ0cAAAAJAAAAAQAAAADAAAA"
    "+AAAAKAAAAAUAAAABwAAAHByb2ZpbGUAxP7///z+//8AAAENGAAAACAAAAAEAAAAAgAAAEAAAAAUAAAABQAAAGlubmVyAAAA"
    "9P7//yz///8AAAENEAAAABgAAAAEAAAAAAAAAAUAAABlbXB0eQAAABz///9U////AAABAxAAAAAcAAAABAAAAAAAAAAFAAAA"
    "c2NvcmUABgAIAAYABgAAAAAAAgCE////AAABDBQAAAAcAAAABAAAAAEAAAAUAAAABQAAAGZsYWdzAAAAeP///7D///8AAAEG"
    "EAAAABgAAAAEAAAAAAAAAAQAAABpdGVtAAAAAKD////Y////AAABBRAAAAAYAAAABAAAAAAAAAAFAAAAbGFiZWwAAADI////"
    "EAAUAAgABgAHAAwAAAAQABAAAAAAAAEGEAAAABwAAAAEAAAAAAAAAAYAAABhY3RpdmUAAAQABAAEAAAAAAAAAP/////oAQAA"
    "FAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMEABgAAACIAAAAAAAAAAAACgAYAAwABAAIAAoAAAAcAQAAEAAAAAIAAAAAAAAA"
    "AAAAABAAAAAAAAAAAAAAAAEAAAAAAAAACAAAAAAAAAABAAAAAAAAABAAAAAAAAAAAQAAAAAAAAAYAAAAAAAAAAAAAAAAAAAA"
    "GAAAAAAAAAAMAAAAAAAAACgAAAAAAAAAGgAAAAAAAABIAAAAAAAAAAAAAAAAAAAASAAAAAAAAAAMAAAAAAAAAFgAAAAAAAAA"
    "AQAAAAAAAABgAAAAAAAAAAEAAAAAAAAAaAAAAAAAAAAAAAAAAAAAAGgAAAAAAAAAAAAAAAAAAABoAAAAAAAAABAAAAAAAAAA"
    "eAAAAAAAAAAAAAAAAAAAAHgAAAAAAAAAAAAAAAAAAAB4AAAAAAAAABAAAAAAAAAAAAAAAAkAAAACAAAAAAAAAAEAAAAAAAAA"
    "AgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAA"
    "AAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAA"
    "AQAAAAAAAAAAAAAAGgAAABoAAAAAAAAAdW5zZWxlY3RlZCBJUEMgY2hpbGQgYnl0ZXMAAAAAAAAAAAAAAgAAAAIAAAAAAAAA"
    "AgAAAAAAAAACAAAAAAAAAAAAAAAAAPg/AAAAAAAAAAApAAAAAAAAACoAAAAAAAAA/////+gBAAAUAAAAAAAAAAwAFgAGAAUA"
    "CAAMAAwAAAAAAwQAGAAAADgAAAAAAAAAAAAKABgADAAEAAgACgAAABwBAAAQAAAAAQAAAAAAAAAAAAAAEAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAA"
    "EAAAAAAAAAAGAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAYAAAAAAAAAAgAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAA"
    "AAAAAAAAAAAgAAAAAAAAAAEAAAAAAAAAKAAAAAAAAAAAAAAAAAAAACgAAAAAAAAACAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAA"
    "MAAAAAAAAAAAAAAAAAAAADAAAAAAAAAACAAAAAAAAAAAAAAACQAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA"
    "AQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAEAAAAAAAAA"
    "AAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAYAAABzZWNvbmQAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAACsAAAAAAAAA/////wAAAAA="
)
FASTPARQUET_PADDED_PLAIN = (
    "UEFSMRUAFTwVPCwVBBUAFQYVCAAAAgAAAAQBAQAAAAAAAAACAAAAAAAAAAAAAAAAAAAAFQAVMhUyLBUEFQAVBhUIAAACAAAA"
    "BAEBAAAAYQIAAABiYgAAAAAAAAAAFQIZPEgGc2NoZW1hFQQAFQQVgAEVAhgCaWQAFQwlAhgEdGV4dCUAABYEGRwZLCYIHBUE"
    "GRUAGRgCaWQVABYEFl4WXhkAFgg8GAgCAAAAAAAAABgIAQAAAAAAAAAWAAAZHBUAFQAVAgAAACZmHBUMGRUAGRgEdGV4dBUA"
    "FgQWVBZUGQAWZjw2AAAZHBUAFQAVAgAAABayARYEABkcGAZwYW5kYXMYpgR7ImNvbHVtbl9pbmRleGVzIjogW3siZmllbGRf"
    "bmFtZSI6IG51bGwsICJtZXRhZGF0YSI6IG51bGwsICJuYW1lIjogbnVsbCwgIm51bXB5X3R5cGUiOiAic3RyIiwgInBhbmRh"
    "c190eXBlIjogIm1peGVkLWludGVnZXIifV0sICJjb2x1bW5zIjogW3siZmllbGRfbmFtZSI6ICJpZCIsICJtZXRhZGF0YSI6"
    "IG51bGwsICJuYW1lIjogImlkIiwgIm51bXB5X3R5cGUiOiAiaW50NjQiLCAicGFuZGFzX3R5cGUiOiAiaW50NjQifSwgeyJm"
    "aWVsZF9uYW1lIjogInRleHQiLCAibWV0YWRhdGEiOiBudWxsLCAibmFtZSI6ICJ0ZXh0IiwgIm51bXB5X3R5cGUiOiAib2Jq"
    "ZWN0IiwgInBhbmRhc190eXBlIjogInVuaWNvZGUifV0sICJjcmVhdG9yIjogeyJsaWJyYXJ5IjogImZhc3RwYXJxdWV0Iiwg"
    "InZlcnNpb24iOiAiMjAyNi4xMS4wIn0sICJpbmRleF9jb2x1bW5zIjogW3sia2luZCI6ICJyYW5nZSIsICJuYW1lIjogbnVs"
    "bCwgInN0YXJ0IjogMCwgInN0ZXAiOiAxLCAic3RvcCI6IDJ9XSwgInBhbmRhc192ZXJzaW9uIjogIjMuMS4yIiwgInBhcnRp"
    "dGlvbl9jb2x1bW5zIjogW119ABguZmFzdHBhcnF1ZXQtcHl0aG9uIHZlcnNpb24gMjAyNi4xMS4wIChidWlsZCAwKQD/AgAA"
    "UEFSMQ=="
)
DUCKDB_PADDED_LEVELS = (
    "UEFSMRUAFegBFegBLBUGFQAVBhUGAAAhAAAAQQQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQQAAAEE8AAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAGEBAAAAYhUCGUw1"
    "ABgNZHVja2RiX3NjaGVtYRUCADUCGAVuYW1lcxUCFQYANQQYBGxpc3QVAgAVDCUCGAdlbGVtZW50JQAAFgQZHBkcJgAcFQwZ"
    "FQAZOAVuYW1lcwRsaXN0B2VsZW1lbnQVABYGFo4CFo4CJgg8GAFiGAFhFgIoAWIYAWEREQAZHBUAFQAVAgAAABaOAhYEJggW"
    "jgIAKChEdWNrREIgdmVyc2lvbiB2Mi4wLjEgKGJ1aWxkIDhkNzgxMTRlOTApGRwcAAAAyAAAAFBBUjE="
)
ARROW_REPLACEMENT = (
    "/////3gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAEAAAAUAAAAEAAUAAgABgAHAAwA"
    "AAAQABAAAAAAAAECEAAAABwAAAAEAAAAAAAAAAIAAABpZAAACAAMAAgABwAIAAAAAAAAAUAAAAD/////iAAAABQAAAAAAAAA"
    "DAAWAAYABQAIAAwADAAAAAADBAAYAAAACAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAPAAAABAAAAABAAAAAAAAAAAAAAACAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAQAAAAEAAAAAAAAAAAAAAAAAAABjAAAAAAAAAP////8AAAAA"
)
ARROW_AMBIGUOUS_STRING_PROJECTION = (
    "/////9gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAMAAAB0AAAANAAAAAQAAACo////"
    "AAABAhAAAAAUAAAABAAAAAAAAAABAAAAZAAAAJj///8AAAABQAAAANT///8AAAECEAAAABQAAAAEAAAAAAAAAAEAAABpAAAA"
    "xP///wAAAAFAAAAAEAAUAAgABgAHAAwAAAAQABAAAAAAAAECEAAAABwAAAAEAAAAAAAAAAIAAABpZAAACAAMAAgABwAIAAAA"
    "AAAAAUAAAAD/////6AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAGAAAAAAAAAAAAAoAGAAMAAQACAAKAAAA"
    "fAAAABAAAAABAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAA"
    "CAAAAAAAAAAIAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAAAMAAAABAAAAAAAAAAAAAAAAAAAA"
    "AQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAqAAAAAAAAAAoAAAAAAAAAFAAAAAAAAAD/////AAAAAA=="
)
ARROW_SKIPPED_NULL = (
    "/////6gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAIAAABEAAAABAAAANT///8AAAEB"
    "EAAAABwAAAAEAAAAAAAAAAYAAAB1bnVzZWQAAAQABAAEAAAAEAAUAAgABgAHAAwAAAAQABAAAAAAAAECEAAAABwAAAAEAAAA"
    "AAAAAAIAAABpZAAACAAMAAgABwAIAAAAAAAAAUAAAAD/////mAAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAA"
    "CAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAPAAAABAAAAABAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "CAAAAAAAAAAAAAAAAgAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAKgAAAAAAAAD/////AAAAAA=="
)
ARROW_LOGICAL_PREFIX = (
    "/////zABAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAMAAADMAAAAjAAAAAQAAABQ////"
    "AAABDBQAAAAYAAAABAAAAAEAAAAQAAAAAwAAAGlkcwB8////eP///wAAAQwUAAAAHAAAAAQAAAABAAAAFAAAAAQAAABpdGVt"
    "AAAAAKj///+k////AAABAhAAAAAYAAAABAAAAAAAAAAEAAAAaXRlbQAAAACY////AAAAAUAAAADU////AAABBRAAAAAcAAAA"
    "BAAAAAAAAAAEAAAAdGV4dAAAAAAEAAQABAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAACAAAA"
    "aWQAAAgADAAIAAcACAAAAAAAAAFAAAAA/////1gBAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAGAAAAIAAAAAAAAAA"
    "AAAKABgADAAEAAgACgAAAMwAAAAQAAAAAwAAAAAAAAAAAAAACwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABgAAAAAAAAA"
    "GAAAAAAAAAABAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAwAAAAAAAAAA0AAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAA"
    "EAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAUAAAAAAAAAAUAAAAAAAAAGgAAAAAAAAAAAAAAAAAAABoAAAAAAAAABgAAAAAAAAA"
    "AAAAAAUAAAADAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAABAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAA"
    "AwAAAAAAAAAAAAAAAAAAACkAAAAAAAAAKgAAAAAAAAArAAAAAAAAAAMAAAAAAAAAAAAAAAQAAAANAAAADQAAAGhlYWR0YWls"
    "LXRleHQAAAAAAAAAAgAAAAMAAAAEAAAAAAAAAAEAAAABAAAAAwAAAAMAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAA"
    "/////wAAAAA="
)
# DuckDB 2.0.1 reuses its level buffer, so the padding after the final logical
# value of a bit-packed run holds stale bits: v = None if r % 3 == 0 else r % 2.
DUCKDB_STALE_PADDING = (
    "UEFSMRUEFRAVFEwVBBUAAAAIHAEAAAAAAAAAFQAV0AEVTCwViAQVBBUGFQYAAGgcQgAAAEG2bdtyAwAEQbt6IQAIAUFmTgEA"
    "KAYAAAAAAAAAAAAAFUAcHAAAHBwAABwcAAAABAAAIAAAAAwIQAAABgAAAAAgAAQQIAAAAAgAAgAIQAAVAhksNQAYDWR1Y2tk"
    "Yl9zY2hlbWEVAgAVAiUCGAF2JR4AFogEGRwZHCYAHBUCGRUEGRgBdhUCFogEFqACFqABJjYmCBwYBAEAAAAYBAAAAAAWrgEW"
    "BBgEAQAAABgEAAAAABERABksFQQVABUCABUAFQQVAgAWqAEVXgAAFqACFogEJggWoAEAKChEdWNrREIgdmVyc2lvbiB2Mi4w"
    "LjEgKGJ1aWxkIDhkNzgxMTRlOTApGRwcAAAAuAAAAFBBUjE="
)
# fastparquet 2026.11.0 pads its V1 dictionary-index pages with eight zero bytes.
FASTPARQUET_PADDED_DICTIONARY = (
    "UEFSMRUEFSQVJEwVBhUAAAABAAAAYQIAAABiYgMAAABjY2MVABUwFTAsFQoVEBUGFQgAAAIAAAADFwgDAAEAAgAAAAAAAAAA"
    "AAAAABUCGSxIBnNjaGVtYRUCABUMJQIYA3RhZyUAABYKGRwZHCYIHBUMGSUAEBkYA3RhZxUAFgoWkAEWkAEZPBgObnVtX2Nh"
    "dGVnb3JpZXMYATMAGAtudW1weV9kdHlwZRgEaW50OAAYC2xhYmVsX2R0eXBlGANzdHIAFkYmCBw2AgAZLBUEFQAVAgAVABUQ"
    "FQIAAAAWkAEWCgAZHBgGcGFuZGFzGKMDeyJjb2x1bW5faW5kZXhlcyI6IFt7ImZpZWxkX25hbWUiOiBudWxsLCAibWV0YWRh"
    "dGEiOiBudWxsLCAibmFtZSI6IG51bGwsICJudW1weV90eXBlIjogInN0ciIsICJwYW5kYXNfdHlwZSI6ICJtaXhlZC1pbnRl"
    "Z2VyIn1dLCAiY29sdW1ucyI6IFt7ImZpZWxkX25hbWUiOiAidGFnIiwgIm1ldGFkYXRhIjogeyJudW1fY2F0ZWdvcmllcyI6"
    "IDMsICJvcmRlcmVkIjogZmFsc2V9LCAibmFtZSI6ICJ0YWciLCAibnVtcHlfdHlwZSI6ICJpbnQ4IiwgInBhbmRhc190eXBl"
    "IjogImNhdGVnb3JpY2FsIn1dLCAiY3JlYXRvciI6IHsibGlicmFyeSI6ICJmYXN0cGFycXVldCIsICJ2ZXJzaW9uIjogIjIw"
    "MjYuMTEuMCJ9LCAiaW5kZXhfY29sdW1ucyI6IFtdLCAicGFuZGFzX3ZlcnNpb24iOiAiMy4xLjIiLCAicGFydGl0aW9uX2Nv"
    "bHVtbnMiOiBbXX0AGC5mYXN0cGFycXVldC1weXRob24gdmVyc2lvbiAyMDI2LjExLjAgKGJ1aWxkIDApAHkCAABQQVIx"
)
# PyArrow 26 write_table(store_schema=False) of an empty {flag: bool, text: string}
# table. The BOOLEAN chunk has no dictionary and no pages: data_page_offset is 0
# and total_compressed_size is 0. The string chunk keeps an empty dictionary page.
PYARROW_EMPTY_CHUNK = (
    "UEFSMRUEFQAVAkwVABUAEgAAABUEGTw1ABgGc2NoZW1hFQQAFQAlAhgEZmxhZwAVDCUCGAR0ZXh0JQBMHAAAABYAGRwZLCYA"
    "HBUAGRUGGRgEZmxhZxUCFgAWABYAJgBJDAAAJgAcFQwZJQAGGRgEdGV4dBUCFgAWHBYeJgAmCCkcFQQVABUCAAAAFhwWACYA"
    "Fh4AKCBwYXJxdWV0LWNwcC1hcnJvdyB2ZXJzaW9uIDI2LjAuMRksHAAAHAAAAKsAAABQQVIx"
)
# PyArrow 26 write_table(row_group_size=25, data_page_size=40, write_batch_size=3,
# compression="snappy", use_dictionary=["text"], store_schema=False) of 40 rows with
# nullable flat columns. Each column splits its row groups at different page
# boundaries (id 6, text 3, flag 25, score 12 rows), and text pages hold dictionary indices.
PYARROW_FLAT_MULTI_PAGE = (
    "UEFSMRUAFVwVSCwVDBUAFQYVBhwYCAUAAAAAAAAAGAgAAAAAAAAAABYCKAgFAAAAAAAAABgIAAAAAAAAAAAREQAAAC4YAgAA"
    "AAM3AA0BAAENCAEWAQE8BAAAAAAAAAAFAAAAAAAAABUAFVwVTCwVDBUAFQYVBhwYCAsAAAAAAAAAGAgGAAAAAAAAABYCKAgL"
    "AAAAAAAAABgIBgAAAAAAAAAREQAAAC4cAgAAAAMvBgAJAQAHCQcEAAgNCDwJAAAAAAAAAAsAAAAAAAAAFQAVXBVMLBUMFQAV"
    "BhUGHBgIEAAAAAAAAAAYCAwAAAAAAAAAFgIoCBAAAAAAAAAAGAgMAAAAAAAAABERAAAALhwCAAAAAx8MAAkBAA0JBwQADg0I"
    "PA8AAAAAAAAAEAAAAAAAAAAVABVsFVQsFQwVABUGFQYcGAgXAAAAAAAAABgIEgAAAAAAAAAWACgIFwAAAAAAAAAYCBIAAAAA"
    "AAAAEREAAAA2HAIAAAAMARIACQEAEwkHBAAUDQgAFQ0IPBYAAAAAAAAAFwAAAAAAAAAVABUMFRAsFQIVABUGFQYcNgIAAAAG"
    "FAIAAAACABUEFTAVMEwVCBUAEgAAGBQCAAAAdzAFBjAyAgAAAHczAgAAAHcxFQAVEhUWLBUGFRAVBhUGHDYCKAJ3MhgCdzAR"
    "EQAAAAkgAgAAAAMFAQMCFQAVFBUYLBUGFRAVBhUGHDYAKAJ3MxgCdzAREQAAAAokAgAAAAYBAgMyABUAFRQVGCwVBhUQFQYV"
    "Bhw2AigCdzMYAncwEREAAAAKJAIAAAADBgIDAgAVABUUFRgsFQYVEBUGFQYcNgIoAncyGAJ3MRERAAAACiQCAAAAAwMCAwcA"
    "FQAVFBUYLBUGFRAVBhUGHDYAKAJ3MhgCdzAREQAAAAokAgAAAAYBAgMcABUAFRQVGCwVBhUQFQYVBhw2AigCdzMYAncxEREA"
    "AAAKJAIAAAADBQIDDgAVABUUFRgsFQYVEBUGFQYcNgAoAnczGAJ3MBERAAAACiQCAAAABgECAwkAFQAVFBUYLBUGFRAVBhUG"
    "HDYCKAJ3MxgCdzIREQAAAAokAgAAAAMGAgMJABUAFRIVFiwVAhUQFQYVBhw2ACgCdzAYAncwEREAAAAJIAIAAAACAQICABUA"
    "FRQVGCwVMhUAFQYVBhwYAQEYAQAWACgBARgBABERAAAACiQCAAAAMgFJkiQBFQAVbBVsLBUYFQAVBhUGHBgEAAAwQBgEAAAA"
    "gBYAKAQAADBAGAQAAACAEREAAAA2GAIAAAAYAQAFAaSAPgAAAD8AAEA/AACAPwAAoD8AAMA/AADgPwAAAEAAABBAAAAgQAAA"
    "MEAVABVsFXAsFRgVABUGFQYcGAQAALhAGAQAAEBAFgAoBAAAuEAYBAAAQEAREQAAADbUAgAAABgBAABAQAAAUEAAAGBAAABw"
    "QAAAgEAAAIhAAACQQAAAmEAAAKBAAACoQAAAsEAAALhAFQAVFBUYLBUCFQAVBhUGHBgEAADAQBgEAADAQBYAKAQAAMBAGAQA"
    "AMBAEREAAAAKJAIAAAACAQAAwEAVABVsFVQsFQwVABUGFQYcGAgeAAAAAAAAABgIGQAAAAAAAAAWACgIHgAAAAAAAAAYCBkA"
    "AAAAAAAAEREAAAA2HAIAAAAMARkACQEAGgkHBAAbDQgAHA0IPB0AAAAAAAAAHgAAAAAAAAAVABVcFUwsFQwVABUGFQYcGAgk"
    "AAAAAAAAABgIIAAAAAAAAAAWAigIJAAAAAAAAAAYCCAAAAAAAAAAEREAAAAuHAIAAAADPiAACQEAIQkHBAAiDQg8IwAAAAAA"
    "AAAkAAAAAAAAABUAFSwVMCwVBhUAFQYVBhwYCCcAAAAAAAAAGAglAAAAAAAAABYCKAgnAAAAAAAAABgIJQAAAAAAAAAREQAA"
    "ABZUAgAAAAMFJQAAAAAAAAAnAAAAAAAAABUEFTAVMEwVCBUAEgAAGBQCAAAAdzEFBjAzAgAAAHcwAgAAAHcyFQAVEhUWLBUG"
    "FRAVBhUGHDYCKAJ3MxgCdzEREQAAAAkgAgAAAAMFAQMCFQAVFBUYLBUGFRAVBhUGHDYAKAJ3MhgCdzAREQAAAAokAgAAAAYB"
    "AgMyABUAFRQVGCwVBhUQFQYVBhw2AigCdzEYAncwEREAAAAKJAIAAAADBgIDAgAVABUUFRgsFQYVEBUGFQYcNgIoAnczGAJ3"
    "MhERAAAACiQCAAAAAwMCAwcAFQAVFBUYLBUGFRAVBhUGHDYAKAJ3MxgCdzEREQAAAAokAgAAAAYBAgMcABUAFRAVFCwVHhUA"
    "FQYVBhwYAQEYAQAWACgBARgBABERAAAACBwCAAAAHgEkSRUAFWwVcCwVGBUAFQYVBhwYBAAAEEEYBAAAyEAWACgEAAAQQRgE"
    "AADIQBERAAAANtQCAAAAGAEAAMhAAADQQAAA2EAAAOBAAADoQAAA8EAAAPhAAAAAQQAABEEAAAhBAAAMQQAAEEEVABUkFSgs"
    "FQYVABUGFQYcGAQAABxBGAQAABRBFgAoBAAAHEEYBAAAFEEREQAAABJEAgAAAAYBAAAUQQAAGEEAABxBFQQZXDUAGAZzY2hl"
    "bWEVCAAVBCUCGAJpZAAVDCUCGAR0ZXh0JQBMHAAAABUAJQIYBGZsYWcAFQglAhgFc2NvcmUAFlAZLBlMJgAcFQQZJQYAGRgC"
    "aWQVAhYyFq4HFuYGJgg8GAgXAAAAAAAAABgIAAAAAAAAAAAWCCgIFwAAAAAAAAAYCAAAAAAAAAAAEREAGRwVABUAFQoAPCkG"
    "GSYIKgAAACYAHBUMGTUABhAZGAR0ZXh0FQIWMhaqBhbOBia6BybuBhw2CigCdzMYAncwEREAGSwVBBUAFQIAFQAVEBUSADwW"
    "UBkGGSYKKAAAACYAHBUAGSUGABkYBGZsYWcVAhYyFloWXia8DTwYAQEYAQAWACgBARgBABERABkcFQAVABUCADwpBhkmADIA"
    "AAAmABwVCBklBgAZGAVzY29yZRUCFjIWhgQWjgQmmg48GAQAAMBAGAQAAACAFgAoBAAAwEAYBAAAAIAREQAZHBUAFQAVBgA8"
    "KQYZJgAyAAAAFrgSFjImCBagEgAZTCYAHBUEGSUGABkYAmlkFQIWHhbuBBbKBCaoEjwYCCcAAAAAAAAAGAgZAAAAAAAAABYE"
    "KAgnAAAAAAAAABgIGQAAAAAAAAAREQAZHBUAFQAVBgA8KQYZJgQaAAAAJgAcFQwZNQAGEBkYBHRleHQVAhYeFuQDFvgDJr4X"
    "JvIWHDYGKAJ3MxgCdzAREQAZLBUEFQAVAgAVABUQFQoAPBYwGQYZJgYYAAAAJgAcFQAZJQYAGRgEZmxhZxUCFh4WVhZaJuoa"
    "PBgBARgBABYAKAEBGAEAEREAGRwVABUAFQIAPCkGGSYAHgAAACYAHBUIGSUGABkYBXNjb3JlFQIWHhbMAhbUAibEGzwYBAAA"
    "HEEYBAAAyEAWACgEAAAcQRgEAADIQBERABkcFQAVABUEADwpBhkmAB4AAAAW9AsWHiaoEhbwCwAoIHBhcnF1ZXQtY3BwLWFy"
    "cm93IHZlcnNpb24gMjYuMC4xGUwcAAAcAAAcAAAcAAAA/QIAAFBBUjE="
)
# PyArrow 26 write_table(compression="snappy", store_schema=False, write_statistics=False)
# of 70,000 nullable int32 values (None when i % 9 == 0, else i % 8). The single row group
# stores dictionary pages of 20,000, 20,000, 20,000 and 10,000 rows.
PYARROW_FLAT_LARGE_GROUP = (
    "UEFSMRUEFUAVREwVEBUAEgAAIHwBAAAAAgAAAAMAAAAEAAAABQAAAAYAAAAHAAAAAAAAABUAFcqYARXOCCwVwLgCFRAVBhUG"
    "HAAAAKVMOO8LAAAR/v379+/fv38QAf4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAG4LAAAPGucLZAN/iMb60VgfGusjY31ErI9o9RGNPqKxRzTW/hgA/hgAkhgAAH/+qQD+qQCe"
    "qQBSqAAAf/5qAf5qAapqAUbBAAB//isC/isCtisCOsEAAH/+7AL+7ALC7AIuwQAAf/6tA/6tA86tAxXBAH/+bgT+bgTabgQJ"
    "wQB//i8F/i8F5i8FCEc01v7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBbnwACXKwBcIBgAAFQAVzpgBFdAILBXAuAIVEBUGFQYc"
    "AAAAp0w88QsAAAN/EAER/v379+/fv/4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAHoLAAALEucLZAN/RzT2iMYa0Vg/GutDY31krI+I9RGtPqLR/hgA/hgAkhgAAH/+qQD+qQCe"
    "qQBSqAAAf/5qAf5qAapqAUbBAAB//isC/isCtisCOsEAAH/+7AL+7ALC7AIuwQAAf/6tA/6tA86tAxXBAH/+bgT+bgTabgQJ"
    "wQB//i8F/i8F5i8FCD6i0f7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7w"
    "Bf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBf7wBbnwACXKwBcINQAAFQAVzpgBFc4ILBXAuAIVEBUGFQYc"
    "AAAAp0w88QsAAAffv38QARH+/fv37/4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4LAP4L"
    "AP4LAP4LAP4LAP4LAP4LAP4LAIILAHQH/v37A39HtPqIRh/R2CMaa0Rj/WisD431kbE+Itb+GAD+GACSGAAAf/6pAP6pAJ6p"
    "AFKoAAB//moB/moBqmoBRsEAAH/+KwL+KwK2KwI6wQAAf/7sAv7sAsLsAi7BAAB//q0D/q0Dzq0DFcEAf/5uBP5uBNpuBAnB"
    "AH/+LwX+LwXmLwUIPiLW/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF"
    "/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF"
    "/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF"
    "/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAFufAAJcrAFwg1AAAVABWwTBWEBSwVoJwBFRAVBhUGHAAA"
    "AJgmPPkFAAAL9+/fv38QARH+/fv+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+CwD+"
    "CwD+CwD+CwD+CwD+CwD+CwCmCwBwBf79A39HxvqIWB/R6iMafURjj2isEY31o7E+NNb+GAD+GACSGAAAf/6pAP6pAJ6pAFKo"
    "AAB//moB/moBqmoBRsEAAH/+KwL+KwK2KwI6wQAAf/7sAv7sAsLsAi7BAAB//q0D/q0Dzq0DFcEAf/5uBP5uBNpuBAnBAH/+"
    "LwX+LwXmLwUIPjTW/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF/vAF"
    "/vAF/vAF/vAF/vAF/vAF/vAFtvAFAFPpc/5yB8ZyBwgGAAAVBBksNQAYBnNjaGVtYRUCABUCJQIYAXYAFuDFCBkcGRwmABwV"
    "Ahk1AAYQGRgBdhUCFuDFCBawmAQWjiEmaCYIKSwVBBUAFQIAFQAVEBUIADwpBhkmxHmczAcAAAAWsJgEFuDFCCYIFo4hACgg"
    "cGFycXVldC1jcHAtYXJyb3cgdmVyc2lvbiAyNi4wLjEZHBwAAACTAAAAUEFSMQ=="
)
ROWS = [{"text": "α", "ids": [1, None, 3]}, {"text": None, "ids": []}, {"text": "", "ids": None}]


def shared_struct_schema(depth, fanout):
    """Return an Arrow IPC stream whose struct levels all reuse one child table.

    Field i stores ``fanout`` child offsets, all aimed at field i + 1, so the
    schema has ``depth + 1`` tables but ``fanout ** depth`` root-to-leaf paths.
    """
    buf, patches, labels = bytearray(4), [(0, "message")], {}

    def align():
        buf.extend(bytes(-len(buf) % 4))

    def table(label, slots):
        # slots[i] is None, (format, value) or ("ref", label).
        align()
        vtable = len(buf)
        buf.extend(bytes(4 + 2 * len(slots)))
        align()
        labels[label] = position = len(buf)
        buf.extend(pack("<i", position - vtable))
        offsets = []
        for slot in slots:
            if slot is None:
                offsets.append(0)
                continue
            kind, value = slot
            if kind == "q":
                buf.extend(bytes(-(len(buf) - position) % 8))
            offsets.append(len(buf) - position)
            if kind == "ref":
                patches.append((len(buf), value))
                buf.extend(bytes(4))
            else:
                buf.extend(pack("<" + kind, value))
        pack_into("<HH", buf, vtable, 4 + 2 * len(slots), len(buf) - position)
        pack_into(f"<{len(slots)}H", buf, vtable + 4, *offsets)

    def vector(label, refs):
        align()
        labels[label] = len(buf)
        buf.extend(pack("<I", len(refs)))
        for ref in refs:
            patches.append((len(buf), ref))
            buf.extend(bytes(4))

    table("message", [None, ("B", 1), ("ref", "schema"), ("q", 0)])
    table("schema", [("h", 0), ("ref", "fields")])
    vector("fields", ["field0"])
    for level in range(depth):
        name = ("ref", "name") if level == 0 else None
        table(f"field{level}", [name, None, ("B", 13), None, None, ("ref", f"children{level}")])
        vector(f"children{level}", [f"field{level + 1}"] * fanout)
    table(f"field{depth}", [("ref", "name") if depth == 0 else None, None, ("B", 13)])
    align()
    labels["name"] = len(buf)
    buf.extend(pack("<I", 1) + b"s\0")
    align()
    for position, label in patches:
        pack_into("<I", buf, position, labels[label] - position)
    return b"\xff\xff\xff\xff" + pack("<I", len(buf)) + bytes(buf) + b"\xff\xff\xff\xff" + bytes(4)


class _Flatbuffer:
    """Lay out an Arrow flatbuffer message. Offsets point forward, so add referents after referrers."""

    def __init__(self):
        self.buf, self.patches, self.labels = bytearray(4), [(0, "message")], {}

    def align(self, width=4):
        self.buf.extend(bytes(-len(self.buf) % width))

    def ref(self, label):
        self.patches.append((len(self.buf), label))
        self.buf.extend(bytes(4))

    def table(self, label, slots):
        # slots[i] is None, ("ref", label) or (struct format, value).
        buf = self.buf
        self.align()
        vtable = len(buf)
        buf.extend(bytes(4 + 2 * len(slots)))
        self.align()
        self.labels[label] = position = len(buf)
        buf.extend(pack("<i", position - vtable))
        offsets = []
        for slot in slots:
            if slot is None:
                offsets.append(0)
                continue
            kind, value = slot
            buf.extend(bytes(-len(buf) % (4 if kind == "ref" else calcsize(kind))))
            offsets.append(len(buf) - position)
            if kind == "ref":
                self.ref(value)
            else:
                buf.extend(pack("<" + kind, value))
        pack_into("<HH", buf, vtable, 4 + 2 * len(slots), len(buf) - position)
        pack_into(f"<{len(slots)}H", buf, vtable + 4, *offsets)

    def vector(self, label, count, payload=b"", refs=()):
        # Place the length word so that 8-byte elements start 8-byte aligned.
        self.buf.extend(bytes((4 - len(self.buf)) % 8))
        self.buf.extend(bytes(4))
        self.labels[label] = len(self.buf) - 4
        pack_into("<I", self.buf, len(self.buf) - 4, count)
        self.buf.extend(payload)
        for ref in refs:
            self.ref(ref)

    def frame(self):
        self.align(8)
        for position, label in self.patches:
            pack_into("<I", self.buf, position, self.labels[label] - position)
        return b"\xff\xff\xff\xff" + pack("<I", len(self.buf)) + bytes(self.buf)


def int8_stream(rows, *, columns=1, shared=False):
    """Return an Arrow IPC stream of int8 columns c0, c1, ... in one record batch.

    Column i holds ``(i + r) % 100`` at row r. With ``shared``, every data
    buffer names column 0's bytes, so the body stores a single column.
    """
    schema = _Flatbuffer()
    schema.table("message", [("h", 4), ("B", 1), ("ref", "schema"), ("q", 0)])
    schema.table("schema", [("h", 0), ("ref", "fields")])
    schema.vector("fields", columns, refs=[f"field{i}" for i in range(columns)])
    for i in range(columns):
        schema.table(f"field{i}", [("ref", f"name{i}"), None, ("B", 2), ("ref", "int"), None, ("ref", "leaf")])
    schema.table("int", [("i", 8), ("B", 1)])
    schema.vector("leaf", 0)
    for i in range(columns):
        name = f"c{i}".encode()
        schema.vector(f"name{i}", len(name), name + b"\0")

    body, spans = bytearray(), []
    for i in range(columns):
        if shared and i:
            spans += [(0, 0), spans[1]]
            continue
        spans += [(0, 0), (len(body), rows)]
        body.extend(bytes((i + r) % 100 for r in range(rows)))
        body.extend(bytes(-len(body) % 8))
    batch = _Flatbuffer()
    batch.table("message", [("h", 4), ("B", 3), ("ref", "batch"), ("q", len(body))])
    batch.table("batch", [("q", rows), ("ref", "nodes"), ("ref", "buffers")])
    batch.vector("nodes", columns, pack("<qq", rows, 0) * columns)
    batch.vector("buffers", len(spans), b"".join(pack("<qq", *span) for span in spans))
    return schema.frame() + batch.frame() + bytes(body) + b"\xff\xff\xff\xff" + bytes(4)



def token_stream(rows):
    """Return one Arrow IPC record batch with a list<int32> ``ids`` and a nullable utf8 ``text`` column.

    Row r holds ``ids`` [3r, 3r + 1, 3r + 2] (empty when r % 5 == 0) and
    ``text`` f"t{r}" (null when r % 3 == 2).
    """
    expected = [
        {"ids": [] if r % 5 == 0 else [3 * r, 3 * r + 1, 3 * r + 2], "text": None if r % 3 == 2 else f"t{r}"}
        for r in range(rows)
    ]
    schema = _Flatbuffer()
    schema.table("message", [("h", 4), ("B", 1), ("ref", "schema"), ("q", 0)])
    schema.table("schema", [("h", 0), ("ref", "fields")])
    schema.vector("fields", 2, refs=["ids", "text"])
    schema.table("ids", [("ref", "ids_name"), ("B", 1), ("B", 12), None, None, ("ref", "ids_children")])
    schema.table("text", [("ref", "text_name"), ("B", 1), ("B", 5), None, None, ("ref", "leaf")])
    schema.vector("ids_children", 1, refs=["item"])
    schema.table("item", [("ref", "item_name"), ("B", 1), ("B", 2), ("ref", "int"), None, ("ref", "leaf")])
    schema.table("int", [("i", 32), ("B", 1)])
    schema.vector("leaf", 0)
    for label, name in (("ids_name", b"ids"), ("text_name", b"text"), ("item_name", b"item")):
        schema.vector(label, len(name), name + b"\0")

    offsets, items, text_offsets, payload, valid = [0], [], [0], bytearray(), bytearray((rows + 7) // 8)
    for r, row in enumerate(expected):
        items.extend(row["ids"])
        offsets.append(len(items))
        if row["text"] is not None:
            valid[r // 8] |= 1 << (r % 8)
            payload.extend(row["text"].encode())
        text_offsets.append(len(payload))
    nulls = sum(row["text"] is None for row in expected)
    body, spans = bytearray(), []
    for buffer in (b"", pack(f"<{rows + 1}i", *offsets), b"", pack(f"<{len(items)}i", *items),
                   bytes(valid), pack(f"<{rows + 1}i", *text_offsets), bytes(payload)):
        spans.append((len(body), len(buffer)))
        body.extend(buffer)
        body.extend(bytes(-len(body) % 8))
    batch = _Flatbuffer()
    batch.table("message", [("h", 4), ("B", 3), ("ref", "batch"), ("q", len(body))])
    batch.table("batch", [("q", rows), ("ref", "nodes"), ("ref", "buffers")])
    nodes = pack("<qq", rows, 0) + pack("<qq", len(items), 0) + pack("<qq", rows, nulls)
    batch.vector("nodes", 3, nodes)
    batch.vector("buffers", len(spans), b"".join(pack("<qq", *span) for span in spans))
    return schema.frame() + batch.frame() + bytes(body) + b"\xff\xff\xff\xff" + bytes(4), expected


class ParquetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "train.parquet"

    def test_flat_writer_projection(self):
        rows = ({"a": 0, "b": False}, {"b": None}, {}, {"a": 3, "b": True})
        names = ("a", "b")
        expected = (([0, 3], [1, 0, 0, 1]), ([False, True], [1, 0, 0, 1]))
        for module in (_jit.native(), _jit.oracles):
            flat = tuple(module.split_struct(rows, None, names))
            self.assertEqual(flat, expected)
            self.assertTrue(all(type(level) is int for _, levels in flat for level in levels))
            self.assertEqual(tuple(module.split_struct((), None, names)), (([], []), ([], [])))
            compact = module.split_struct(rows, None, names, True)
            self.assertEqual(tuple(compact), tuple((v, bytes(d)) for v, d in expected))
            with self.assertRaises(ValueError):
                module.split_struct(rows, (0,) * len(rows), names, True)
            # Nested projections must still preserve one slot per parent.
            nested = module.split_struct(rows, (0, 0, 0, 0), names)
            self.assertEqual(nested[0][0], [0, None, None, 3])
            with self.assertRaisesRegex(ValueError, "Expected Parquet rows"):
                module.split_struct(({"unexpected": 1}, None), None, names)
            with self.assertRaisesRegex(ValueError, "Unexpected struct field"):
                module.split_struct(({"unexpected": 1},), None, names)

    def test_writer_tracks_packed_offsets_across_columns_and_groups(self):
        rows = [{"id": i, "text": "abc" * (i * 50)} for i in range(5)]
        schema = {"id": "int64", "text": "string"}
        write_column = parquet._write_column

        def checked(file, column, layout, compression, offset):
            self.assertEqual(file.tell(), offset)
            chunk, size, packed = write_column(file, column, layout, compression, offset)
            self.assertEqual(file.tell(), offset + packed)
            return chunk, size, packed

        for compression in ("none", "gzip"):
            with patch.object(parquet, "_write_column", checked):
                Parquet.save(self.path, rows, schema=schema, row_group_size=2, compression=compression)
            self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_flat_writer_missing_values_and_atomic_failure(self):
        schema = {"i": "int64", "s": "string", "b": "bool"}
        rows = [{"i": 0, "s": "", "b": False}, {"s": None}, {}, {"i": -1, "s": "ok", "b": True}]
        expected = [{key: row.get(key) for key in schema} for row in rows]
        images = []
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                Parquet.save(self.path, iter(rows), schema=schema, row_group_size=2)
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                images.append(self.path.read_bytes())
                for bad in (None, 7, {"extra": 1}):
                    with self.assertRaises(ValueError):
                        Parquet.save(self.path, rows + [bad], schema=schema, row_group_size=2)
                    self.assertEqual(self.path.read_bytes(), images[-1])
        self.assertEqual(images[0], images[1])

    def test_expand_nulls(self):
        values = (False, 0, "", b"", 3)
        defs = bytes([0, 1, 1, 0, 1, 0, 1, 1, 0])
        expected = (None, False, 0, None, "", None, b"", 3, None)
        for codec in (_jit.native(), _jit.oracles):
            self.assertEqual(codec.expand_nulls(b"", ()), ())
            self.assertEqual(codec.expand_nulls(bytes(17), ()), (None,) * 17)
            self.assertEqual(codec.expand_nulls(defs, values), expected)
            for bad, items in ((b"\x02", (1,)), (b"\x01", ()), (bytes(1), (1,)), (b"", (1,))):
                with self.assertRaises(ValueError):
                    codec.expand_nulls(bad, items)
            with self.assertRaises(TypeError):
                codec.expand_nulls(bytearray(defs), values)
            with self.assertRaises(TypeError):
                codec.expand_nulls(defs, list(values))
        self.assertEqual(parquet._flat_values(defs, iter(values), 1), expected)

    def test_list_definition_counts_across_row_groups(self):
        rows = [{"items": items} for items in ([1, 2], [3], [], None, [4, None], [5])]
        Parquet.save(self.path, rows, schema={"items": ["int32"]}, row_group_size=2)
        self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_nullable_flat_columns_with_and_without_lists(self):
        rows = [{"i": None if i % 3 else i, "s": str(i) if i % 2 else None,
                 "flag": None if i % 7 == 0 else i % 2 == 0} for i in range(513)]
        schema = {"i": "int64", "s": "string", "flag": "bool"}
        for nested in (False, True):
            if nested:
                schema["tags"] = ["int32"]
                for i, row in enumerate(rows):
                    row["tags"] = [i, i + 1]
            Parquet.save(self.path, rows, schema=schema, row_group_size=256)
            self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_format_namespaces_resolve_files_like_load(self):
        import datashoal

        self.assertEqual(
            sorted(datashoal.__all__),
            [
                "ArrowIPC", "Dataset", "DownloadConfig", "NativeExtensionError", "Parquet", "SafeTensors",
                "hf_compat", "load", "upload",
            ],
        )
        for removed in ("read", "download", "read_parquet", "read_parquet_buffers", "write_parquet", "read_arrow_ipc"):
            self.assertFalse(hasattr(datashoal, removed), removed)
        self.assertFalse(hasattr(datashoal.SafeTensors, "read_tensors"))
        Parquet.save(self.path, [{"id": 1}, {"id": 2}], schema={"id": "int32"})
        folder = self.path.parent
        self.assertEqual(Parquet.load(folder, file=self.path.name, columns=["id"]).collect(), [{"id": 1}, {"id": 2}])
        self.assertEqual(b"".join(Parquet.load_buffers(folder, "id", file=self.path.name)), bytes([1, 0, 0, 0, 2, 0, 0, 0]))
        self.assertEqual(load([self.path, self.path], type="dataset").collect(), [{"id": 1}, {"id": 2}] * 2)
        with self.assertRaises(ValueError):
            load([self.path], type="model")
        with self.assertRaises(FileNotFoundError):
            Parquet.load(folder, file="missing.parquet")

    def test_pyarrow_empty_column_chunk_without_pages(self):
        self.path.write_bytes(base64.b64decode(PYARROW_EMPTY_CHUNK))
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), [])
                self.assertEqual(list(Parquet.load(self.path)), [])
                self.assertEqual(list(Parquet.load(self.path, columns=["flag"])), [])
                self.assertEqual(list(Parquet.load(self.path).batches(2)), [])
                self.assertEqual(Parquet.load(self.path).take(1), [])

    def test_pageless_column_chunk_must_be_empty(self):
        # Only a chunk without values may omit its pages; a declared value
        # count or byte extent still needs a valid data page offset.
        for values, size in ((1, 0), (0, 1)):
            # Rewrite the flag chunk's zigzag num_values (field 5) and
            # total_compressed_size (field 7) in place; offset 9 stays zero.
            original = b"flag\x15\x02\x16\x00\x16\x00\x16\x00\x26\x00"
            changed = b"flag\x15\x02\x16%c\x16\x00\x16%c\x26\x00" % (values * 2, size * 2)
            data = base64.b64decode(PYARROW_EMPTY_CHUNK)
            self.assertEqual(data.count(original), 1)
            self.path.write_bytes(data.replace(original, changed))
            for name, backend in backends():
                with self.subTest(values=values, size=size, backend=name), backend, \
                        self.assertRaises(ValueError):
                    Parquet.load(self.path).collect()

    def test_column_chunks_ignore_a_nonpositive_dictionary_page_offset(self):
        # parquet-mr before 1.12 (PARQUET-1850) wrote dictionary_page_offset 0 for
        # every chunk without a dictionary. parquet-mr and Arrow ignore an offset
        # that is not positive and read the chunk from its first data page.
        rows = [{"id": n, "text": f"t{n}", "tags": [n] * (n % 3)} for n in range(5)]
        schema = {"id": "int64", "text": "string", "tags": ["int32"]}
        write_column = parquet._write_column
        for offset in (0, -1, -(1 << 40)):
            def with_dictionary_offset(*args, offset=offset):
                chunk, size, packed = write_column(*args)
                chunk[1][2].append((11, _compact.I64, offset))
                return chunk, size, packed

            with patch.object(parquet, "_write_column", with_dictionary_offset):
                Parquet.save(self.path, rows, schema=schema, row_group_size=2)
            for name, backend in backends():
                with self.subTest(offset=offset, backend=name), backend:
                    self.assertEqual(Parquet.load(self.path).collect(), rows)
                    self.assertEqual(list(Parquet.load(self.path, columns=["tags"])), [{"tags": r["tags"]} for r in rows])
                    self.assertEqual(Parquet.load(self.path).take(3), rows[:3])
                    self.assertEqual(
                        [list(b) for b in Parquet.load_buffers(self.path, "id")], [[0, 1], [2, 3], [4]]
                    )
        # A positive dictionary offset is still where reading starts.
        def misplaced(*args):
            chunk, size, packed = write_column(*args)
            chunk[1][2].append((11, _compact.I64, chunk[1][2][-1][2] - 1))
            return chunk, size, packed

        with patch.object(parquet, "_write_column", misplaced):
            Parquet.save(self.path, rows, schema=schema, row_group_size=2)
        for name, backend in backends():
            with self.subTest(misplaced=True, backend=name), backend, self.assertRaises(ValueError):
                Parquet.load(self.path).collect()

    def test_page_headers_beyond_the_native_budget_use_the_streaming_reader(self):
        rows = [{"id": n, "text": str(n)} for n in range(5)]
        Parquet.save(self.path, rows, schema={"id": "int32", "text": "string"}, row_group_size=2)
        data = self.path.read_bytes()
        size = int.from_bytes(data[-8:-4], "little")
        footer = data[-8 - size : -8]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                module = _jit.native()
                real = module.compact_fields
                calls = []

                def oversized(raw):
                    # Report every page header as larger than the buffered budgets.
                    if raw == footer:
                        return real(raw)
                    calls.append(len(raw))
                    raise EOFError("Incomplete compact value")

                stub = (
                    patch.dict(_jit._ORACLES, compact_fields=oversized)
                    if module is _jit.oracles
                    else patch.object(module, "compact_fields", oversized)
                )
                with stub:
                    self.assertEqual(Parquet.load(self.path).collect(), rows)
                self.assertTrue(calls)

    def test_duckdb_parquet_padded_levels(self):
        self.path.write_bytes(base64.b64decode(DUCKDB_PADDED_LEVELS))
        expected = [{"names": None}, {"names": ["a", "b"]}]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)

    def test_fastparquet_padded_plain_pages(self):
        self.path.write_bytes(base64.b64decode(FASTPARQUET_PADDED_PLAIN))
        expected = [{"id": 1, "text": "a"}, {"id": 2, "text": "bb"}]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual([v for page in Parquet.load_buffers(self.path, "id") for v in page], [1, 2])

    def test_fastparquet_padded_dictionary_pages(self):
        self.path.write_bytes(base64.b64decode(FASTPARQUET_PADDED_DICTIONARY))
        expected = [{"tag": "a"}, {"tag": "bb"}, {"tag": "a"}, {"tag": None}, {"tag": "ccc"}]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual(list(Parquet.load(self.path)), expected)

    def test_parquet_padded_runs_validate_whole_group_and_expose_logical_values(self):
        # Two logical one-bit values, another filled slot within the same byte,
        # and a complete trailing padding group. Writers leave arbitrary bits in
        # padding, so its content is ignored while its length is still checked.
        native, oracle = _jit.native(), _jit.oracles
        for padding in (b"\x00", b"\x01", b"\xff"):
            valid = b"\x05\x05" + padding
            with python_oracles():
                self.assertEqual(parquet.codec.hybrid(valid, 1, 2), [1, 0])
                self.assertEqual(oracle.binary_levels(valid, 2), [1, 0])
                self.assertEqual(tuple(oracle.dictionary_values(b"\x01" + valid, ("a", "b"), 2)), ("b", "a"))
            self.assertEqual(native.binary_levels(valid, 2), b"\x01\x00")
            self.assertEqual(native.dictionary_values(b"\x01" + valid, ("a", "b"), 2), ("b", "a"))
        truncated = b"\x05\x05"
        with python_oracles():
            with self.assertRaises(ValueError):
                parquet.codec.hybrid(truncated, 1, 2)
            with self.assertRaises(ValueError):
                oracle.binary_levels(truncated, 2)
            with self.assertRaises(ValueError):
                oracle.dictionary_values(b"\x01" + truncated, ("a", "b"), 2)
        with self.assertRaises(ValueError):
            native.binary_levels(truncated, 2)
        with self.assertRaises(ValueError):
            native.dictionary_values(b"\x01" + truncated, ("a", "b"), 2)

    def test_overlong_level_run_headers_are_rejected_at_every_level_width(self):
        # A Parquet run header is a 32-bit ULEB128 value of at most five bytes.
        # One-bit levels decode natively and two-bit levels in Python; both must
        # agree on the same page whatever the column's maximum level.
        encode = parquet.codec.encode_levels

        def padded(levels, width, extra):
            out = encode(levels, width)
            groups = (len(levels) + 7) // 8 * 2 + 1
            size = len(_compact.varint(groups))
            header = bytearray(_compact.varint(groups))
            header[-1] |= 128
            return bytes(header) + b"\x80" * (extra - 1) + b"\x00" + out[size:]

        rows = [{"flat": None, "nested": [None]}, {"flat": 1, "nested": [2]}]
        schema = {"flat": "int64", "nested": ["int64"]}
        # One-bit levels pad both columns (nested repetitions); wider levels pad only nested definitions.
        for wide, columns in ((False, ("flat", "nested")), (True, ("nested",))):
            for extra, valid in ((5 - 1, True), (6 - 1, False)):
                def stub(levels, width):
                    return padded(levels, width, extra) if (width > 1) == wide else encode(levels, width)

                with patch.object(parquet.codec, "encode_levels", stub):
                    Parquet.save(self.path, rows, schema=schema, compression="none")
                for column in columns:
                    expected = [{column: row[column]} for row in rows]
                    for name, backend in backends():
                        with self.subTest(wide=wide, extra=extra, column=column, backend=name), backend:
                            if valid:
                                self.assertEqual(Parquet.load(self.path, columns=[column]).collect(), expected)
                            else:
                                with self.assertRaises(ValueError):
                                    Parquet.load(self.path, columns=[column]).collect()

    def test_duckdb_parquet_stale_level_padding(self):
        self.path.write_bytes(base64.b64decode(DUCKDB_STALE_PADDING))
        expected = [{"v": None if r % 3 == 0 else r % 2} for r in range(260)]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual(list(Parquet.load(self.path)), expected)

    def test_external_pages(self):
        self.path.write_bytes(base64.b64decode(PARQUET))
        self.assertEqual(list(load(self.path, type="dataset")), ROWS)
        self.assertEqual(list(Parquet.load(self.path, columns=["ids"])), [{"ids": r["ids"]} for r in ROWS])
        rows = hf_compat.load_dataset("parquet", data_files=self.path, split="train[:2]", streaming=True)
        self.assertEqual(list(rows), ROWS[:2])

    def test_arrow_byte_arrays_on_both_backends(self):
        payload = "αb".encode()
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                for width, fmt in ((4, "i"), (8, "q")):
                    offsets = memoryview(pack("<4" + fmt, 0, 2, 2, len(payload)))
                    self.assertEqual(_arrow_values(offsets, payload, width, True), ["α", "", "b"])
                    self.assertEqual(_arrow_values(offsets, payload, width, False), [payload[:2], b"", b"b"])
                    self.assertEqual(_arrow_values(pack("<" + fmt, 0), b"", width, True), [])
                    for bounds in ((-1, 1), (0, 4), (0, 2, 1, 3)):
                        with self.assertRaisesRegex(ValueError, "Invalid Arrow offsets"):
                            _arrow_values(pack(f"<{len(bounds)}{fmt}", *bounds), payload, width, True)
                    with self.assertRaises(UnicodeDecodeError):
                        _arrow_values(pack("<2" + fmt, 0, 1), payload, width, True)
                    with self.assertRaisesRegex(TypeError, "immutable"):
                        _arrow_values(offsets, memoryview(bytearray(payload)).toreadonly(), width, False)

    def test_arrow_null_utf8_slots_are_not_decoded(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_WITH_NULL_UTF8))
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(ArrowIPC.load(path).collect(), [
                    {"text": None, "large": None},
                    {"text": "a", "large": "a"},
                ])

    def test_arrow_byte_array_validity_buffers_on_both_backends(self):
        offsets = pack("<3i", 0, 1, 2)
        payload = b"\xffa"
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(_arrow_values(offsets, payload, 4, True, memoryview(b"\x02")), [None, "a"])
                self.assertEqual(_arrow_values(offsets, payload, 4, False, b"\x02"), [None, b"a"])
                with self.assertRaisesRegex(ValueError, "Missing Arrow validity bits"):
                    _arrow_values(offsets, payload, 4, True, b"")
                with self.assertRaisesRegex(TypeError, "immutable"):
                    _arrow_values(offsets, payload, 4, True, memoryview(bytearray(b"\x02")).toreadonly())
                with self.assertRaises(UnicodeDecodeError):
                    _arrow_values(offsets, payload, 4, True, b"\x03")

    def test_arrow_stream(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW))
        self.assertEqual(list(load(path, type="dataset")), ROWS)
        self.assertEqual(list(ArrowIPC.load(path, columns=["text"])), [{"text": r["text"]} for r in ROWS])

        sampled = ArrowIPC.sample([path, path], 4, rng=random.Random(91))
        self.assertEqual(sampled, random.Random(91).sample(ROWS * 2, 4))

    def test_arrow_chunked_integer_buffers_decode_only_the_declared_rows(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_WITH_PADDED_INTEGERS))
        expected = [{"id": 41}, {"id": 42}, {"id": 43}]
        self.assertEqual(ArrowIPC.load(path).collect(), expected)
        self.assertEqual(ArrowIPC.load(path, columns=["id"]).collect(), expected)

    def test_arrow_reads_sliced_nested_list_offsets(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_UNDERFILLED_NESTED_BATCH))
        self.assertEqual(ArrowIPC.load(path).collect(), [{"x": [[1]]}, {"x": []}, {"x": [[2]]}])

    def test_arrow_rejects_unsupported_endianness_and_missing_schema(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_BIG_ENDIAN))
        with self.assertRaisesRegex(ValueError, "little-endian"):
            ArrowIPC.load(path).collect()
        for data in (b"", bytes.fromhex("ffffffff00000000")):
            with self.subTest(data=data):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "Missing Arrow IPC schema"):
                    ArrowIPC.load(path).collect()
        wire = base64.b64decode(ARROW)
        schema_end = 8 + int.from_bytes(wire[4:8], "little")
        path.write_bytes(wire[:schema_end])
        self.assertEqual(ArrowIPC.load(path).collect(), [])

    def test_arrow_rejects_malformed_frames_and_integer_widths_as_value_errors(self):
        path = self.path.with_suffix(".arrow")
        # A metadata frame shorter than its 4-byte root offset.
        for size in (1, 2, 3):
            with self.subTest(frame_size=size):
                path.write_bytes(b"\xff\xff\xff\xff" + pack("<I", size) + bytes(size) + bytes(8))
                with self.assertRaisesRegex(ValueError, "Invalid Arrow stream frame"):
                    ArrowIPC.load(path).collect()

        # Rewrite the schema's Int.bitWidth to values Arrow does not define.
        wire = bytearray(base64.b64decode(ARROW_WITH_PADDED_INTEGERS))
        metadata = bytes(wire[8 : 8 + int.from_bytes(wire[4:8], "little")])
        message = arrow._Table(metadata, int.from_bytes(metadata[:4], "little"))
        (field,) = message.child(2).children(1, [len(metadata)])
        width = 8 + field.child(3).field(0)
        self.assertEqual(int.from_bytes(wire[width : width + 4], "little", signed=True), 64)
        for bits in (0, 7, 12, 128, -1):
            wire[width : width + 4] = pack("<i", bits)
            path.write_bytes(wire)
            for columns in (None, ["id"]):
                with self.subTest(bits=bits, columns=columns):
                    with self.assertRaisesRegex(ValueError, "Invalid Arrow integer width"):
                        ArrowIPC.load(path, columns=columns).collect()

    def test_arrow_schema_bounds_fields_reached_through_shared_tables(self):
        path = self.path.with_suffix(".arrow")
        # An unshared chain at the deepest supported nesting still loads.
        path.write_bytes(shared_struct_schema(32, 1))
        self.assertEqual(ArrowIPC.load(path, columns=[]).take(1), [])

        # Two references per level reach 2 ** 32 fields from about 1.4 KB of
        # metadata. Count schema visits so an unbounded walk fails quickly.
        wire = shared_struct_schema(32, 2)
        self.assertLess(len(wire), 2048)
        path.write_bytes(wire)
        visits = 0
        field = arrow._field

        def counted(*args, **kwargs):
            nonlocal visits
            visits += 1
            if visits > 10_000:
                raise AssertionError("Arrow schema walk was not bounded by its metadata")
            return field(*args, **kwargs)

        with patch.object(arrow, "_field", counted):
            for read in (
                lambda: ArrowIPC.load(path, columns=[]).take(1),
                lambda: ArrowIPC.load(path, columns=["missing"]).collect(),
                lambda: ArrowIPC.sample([path], 1, rng=random.Random(0)),
            ):
                visits = 0
                with self.assertRaisesRegex(ValueError, "more field references than its metadata"):
                    read()
                self.assertLessEqual(visits, len(wire) // 4)

    def test_arrow_batches_cannot_decode_one_body_span_for_many_columns(self):
        path = self.path.with_suffix(".arrow")
        # Eight rows fill each column exactly, so the buffers use the whole body.
        expected = [{f"c{i}": (i + r) % 100 for i in range(3)} for r in range(8)]
        path.write_bytes(int8_stream(8, columns=3))
        self.assertEqual(ArrowIPC.load(path).collect(), expected)
        self.assertEqual(ArrowIPC.sample([path], 8, rng=random.Random(5)), random.Random(5).sample(expected, 8))

        # Pointing every data buffer at column 0 would let a body of one column
        # decode as all of them: 256 columns of 1 MiB cost 2.6 GiB of RSS.
        path.write_bytes(int8_stream(8, columns=3, shared=True))
        for read in (
            lambda: ArrowIPC.load(path).collect(),
            lambda: ArrowIPC.load(path, columns=["c2"]).take(1),
            lambda: ArrowIPC.sample([path], 1, rng=random.Random(0), columns=["c1"]),
        ):
            with self.assertRaisesRegex(ValueError, "Arrow buffers overlap or exceed the batch body"):
                read()

    def test_arrow_rejects_duplicate_selected_names(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_DUPLICATE_NAMES))
        for columns in (None, ["id"]):
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, "Duplicate.*id"):
                ArrowIPC.load(path, columns=columns).collect()
        self.assertEqual(ArrowIPC.load(path, columns=["unique"]).collect(), [{"unique": 9}])

    def test_arrow_sample_closes_after_its_last_selected_batch(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW))
        calls = []
        original = arrow._batches

        def observe(*args, **kwargs):
            with closing(original(*args, **kwargs)) as batches:
                for batch in batches:
                    calls.append(kwargs.get("wanted"))
                    yield batch

        self.assertEqual(random.Random(1).sample(range(len(ROWS)), 1), [0])
        with patch.object(arrow, "_batches", observe):
            actual = ArrowIPC.sample([path], 1, rng=random.Random(1))
        self.assertEqual(actual, ROWS[:1])
        self.assertEqual(calls, [None, None, [0]])

    def test_arrow_sample_decodes_only_the_selected_rows_of_a_batch(self):
        path = self.path.with_suffix(".arrow")
        wire, expected = token_stream(20_000)
        path.write_bytes(wire)
        self.assertEqual(ArrowIPC.load(path).collect(), expected)

        # One sampled row of a 20,000-row batch must not read or decode the
        # whole batch body, which is up to 256 MiB per batch.
        read = MappedReader.read
        for name, backend in backends():
            with backend:
                for count, seed in ((1, 3), (5, 11)):
                    reads = []

                    def record_read(reader, size):
                        data = read(reader, size)
                        reads.append(len(data))
                        return data

                    with self.subTest(backend=name, count=count):
                        with patch.object(MappedReader, "read", record_read), \
                                patch.object(arrow, "_arrow_values", wraps=arrow._arrow_values) as decode:
                            actual = ArrowIPC.sample([path], count, rng=random.Random(seed))
                        self.assertEqual(actual, random.Random(seed).sample(expected, count))
                        self.assertLess(sum(reads), 4096)
                        decoded = sum(len(call.args[0]) // call.args[2] - 1 for call in decode.call_args_list)
                        self.assertLessEqual(decoded, count)

        # Every selection pattern, including adjacent rows, both batch edges
        # and null strings, matches the rows streamed in order.
        small = self.path.with_name("small.arrow")
        wire, expected = token_stream(37)
        small.write_bytes(wire)
        for name, backend in backends():
            with backend:
                for count in (1, 2, 7, 36, 37):
                    for seed in range(6):
                        with self.subTest(backend=name, count=count, seed=seed):
                            self.assertEqual(
                                ArrowIPC.sample([small, small], count, rng=random.Random(seed),
                                                columns=["text", "ids"]),
                                random.Random(seed).sample(expected * 2, count),
                            )
                            self.assertEqual(
                                ArrowIPC.sample([small], count, rng=random.Random(seed), columns=["ids"]),
                                [{"ids": row["ids"]} for row in random.Random(seed).sample(expected, count)],
                            )

    def test_arrow_prefix_reads_only_required_offsets_and_payload(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_LOGICAL_PREFIX))
        rows = ArrowIPC.load(path).collect()
        with patch.object(arrow, "_arrow_values", wraps=arrow._arrow_values) as decode:
            self.assertEqual(ArrowIPC.load(path).take(1), [{"id": 41, "text": "head", "ids": [[1], []]}])
        self.assertEqual([(len(args[0]), len(args[1])) for args, _ in decode.call_args_list], [(8, 4)])
        self.assertEqual(ArrowIPC.load(path, columns=["text"]).take(2), [
            {"text": row["text"]} for row in rows[:2]
        ])
        self.assertEqual(ArrowIPC.load(path, columns=[]).take(1), [{}])

    def test_arrow_projection_skips_null_field_without_consuming_buffers(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_SKIPPED_NULL))
        self.assertEqual(ArrowIPC.load(path, columns=["id"]).collect(), [{"id": 42}])

    def test_arrow_projection_requires_a_sequence_of_column_names(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_AMBIGUOUS_STRING_PROJECTION))
        with self.assertRaisesRegex(TypeError, "sequence of column names"):
            ArrowIPC.load(path, columns="id").collect()
        with self.assertRaisesRegex(TypeError, "sequence of column names"):
            ArrowIPC.sample([path], 1, rng=random.Random(0), columns="id")

    def test_arrow_sample_rejects_an_atomically_replaced_shard(self):
        path = self.path.with_suffix(".arrow")
        replacement = path.with_name("replacement.arrow")
        path.write_bytes(base64.b64decode(ARROW_LOGICAL_PREFIX))
        replacement.write_bytes(base64.b64decode(ARROW_REPLACEMENT))

        class ReplacingRng(random.Random):
            def sample(self, population, k, *, counts=None):
                result = super().sample(population, k, counts=counts)
                replacement.replace(path)
                return result

        with self.assertRaisesRegex(ValueError, "Arrow IPC shard changed"):
            ArrowIPC.sample([path], 1, rng=ReplacingRng(0))

    def test_arrow_integer_buffer_validates_full_span_and_reads_logical_prefix(self):
        field = (2, "Q", [])
        data = pack("<3Q", 2**63, 42, 43)

        def read_prefix(offset, size):
            self.assertEqual((offset, size), (0, 16))
            return data[offset : offset + size]

        self.assertEqual(
            _array(field, iter([(2, 0)]), iter([(0, 0), (0, 24)]), 24, read_prefix, True),
            ([2**63, 42], 2),
        )
        for decode in (True, False):
            for length, message in ((15, "Invalid Arrow integer buffer"), (25, "Invalid Arrow buffer")):
                with self.subTest(decode=decode, length=length), self.assertRaisesRegex(ValueError, message):
                    _array(field, iter([(2, 0)]), iter([(0, 0), (0, length)]), 24, read_prefix, decode)

    def test_arrow_projection_does_not_read_discarded_payload(self):
        path = self.path.with_suffix(".arrow")
        wire = base64.b64decode(ARROW)
        path.write_bytes(wire)
        discarded = "α".encode()
        offset = wire.index(discarded)
        reads = []
        read = MappedReader.read

        def record_read(reader, size):
            start = reader.tell()
            data = read(reader, size)
            if data:
                reads.append((start, start + len(data)))
            return data

        with patch.object(MappedReader, "read", record_read):
            rows = ArrowIPC.load(path, columns=["ids"]).collect()

        self.assertEqual(rows, [{"ids": row["ids"]} for row in ROWS])
        self.assertFalse(any(start < offset + len(discarded) and end > offset for start, end in reads))

    def test_arrow_project_past_floating_point_columns(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW_WITH_FLOATS))
        rows = [{"text": "a"}, {"text": "海"}]

        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(ArrowIPC.load(path, columns=["text"]).collect(), rows)
                self.assertEqual(ArrowIPC.load(path, columns=[]).collect(), [{}, {}])
                self.assertEqual(
                    ArrowIPC.sample([path], 2, rng=random.Random(91), columns=["text"]),
                    random.Random(91).sample(rows, 2),
                )
                with self.assertRaisesRegex(ValueError, "Unsupported Arrow IPC fixture field type 3"):
                    ArrowIPC.load(path, columns=["half"]).collect()
                with self.assertRaisesRegex(ValueError, "Unsupported Arrow IPC fixture field type 3"):
                    ArrowIPC.load(path).collect()

    def test_arrow_sample_validates_count_before_opening_shards(self):
        missing = self.path.with_suffix(".arrow")
        rng = random.Random(91)
        state = rng.getstate()
        self.assertEqual(ArrowIPC.sample([missing], 0, rng=rng), [])
        with self.assertRaisesRegex(ValueError, "count must be nonnegative"):
            ArrowIPC.sample([missing], -1, rng=rng)
        self.assertEqual(rng.getstate(), state)

    def test_arrow_projects_past_boolean_and_struct_columns(self):
        path = self.path.with_suffix(".arrow")
        wire = base64.b64decode(ARROW_WITH_BOOL_STRUCT)
        path.write_bytes(wire)
        rows = [{"id": 41}, {"id": 42}, {"id": 43}]
        payload = b"unselected IPC child bytes"
        offset = wire.index(payload)
        read = MappedReader.read

        def read_selected(reader, size):
            start = reader.tell()
            data = read(reader, size)
            self.assertTrue(start >= offset + len(payload) or start + len(data) <= offset)
            return data

        with patch.object(MappedReader, "read", read_selected):
            self.assertEqual(ArrowIPC.load(path, columns=["id"]).collect(), rows)
            rng = random.Random(91)
            self.assertEqual(
                ArrowIPC.sample([path], 3, rng=rng, columns=["id"]),
                random.Random(91).sample(rows, 3),
            )
        for name, kind in (("active", 6), ("profile", 13)):
            with self.assertRaisesRegex(ValueError, f"Unsupported Arrow IPC fixture field type {kind}"):
                ArrowIPC.load(path, columns=[name]).collect()

    def test_arrow_skipped_boolean_and_struct_metadata_is_validated(self):
        def unexpected_read(*args):
            self.fail("Projection tried to read an unselected payload")

        boolean = (6, "", ())
        struct_field = (13, "", (boolean,))
        with self.assertRaisesRegex(ValueError, "Invalid Arrow boolean buffer"):
            _array(boolean, iter([(9, 0)]), iter([(0, 0), (0, 1)]), 1, unexpected_read, False)
        with self.assertRaisesRegex(ValueError, "Arrow struct child length mismatch"):
            _array(struct_field, iter([(1, 0), (0, 0)]), iter([(0, 0)] * 3), 0, unexpected_read, False)
        with self.assertRaisesRegex(ValueError, "Missing Arrow field node"):
            _array(struct_field, iter([(1, 0)]), iter([(0, 0)]), 0, unexpected_read, False)
        with self.assertRaisesRegex(ValueError, "Missing Arrow buffer"):
            _array(boolean, iter([(1, 0)]), iter([(0, 0)]), 0, unexpected_read, False)

    def test_read_write(self):
        schema = {"turns": [{"content": "string", "ids": ["int32"]}], "done": "bool", "raw": "binary"}
        rows = [
            {"turns": v, "done": True, "raw": b"abc"}
            for v in (None, [], [None], [{"ids": [1, None], "content": "☃"}, {"ids": [], "content": None}])
        ]
        for compression in ("gzip", "none"):
            Parquet.save(self.path, rows, schema=schema, row_group_size=2, compression=compression)
            dataset = load(self.path, type="dataset")
            start = Barrier(4)

            def read_together(_):
                start.wait(timeout=5)
                return list(dataset)

            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(read_together, range(4))), [rows] * 4)
            with self.assertRaises((TypeError, ValueError)):
                Parquet.save(self.path, rows + [{"unknown": 1}], schema=schema, row_group_size=1)
            self.assertEqual(list(dataset), rows)
        Parquet.save(self.path, [], schema=schema)
        self.assertEqual(list(load(self.path, type="dataset")), [])

    def test_writer_reports_mistyped_and_out_of_range_numbers_without_replacing_destination(self):
        Parquet.save(self.path, [{"x": 1}], schema={"x": "int64"})
        original = self.path.read_bytes()
        cases = (
            ("int32", "7", TypeError),
            ("int64", 1.5, TypeError),
            ("int64", b"7", TypeError),
            ("float32", "1.5", TypeError),
            ("float64", [1.0], TypeError),
            ("int32", 1 << 31, ValueError),
            ("int32", -(1 << 31) - 1, ValueError),
            ("int64", 1 << 63, ValueError),
            ("float32", 1e300, ValueError),
            ("float64", 10**400, ValueError),
        )
        for kind, value, error in cases:
            with self.subTest(kind=kind, value=value), self.assertRaisesRegex(error, "for x"):
                Parquet.save(self.path, [{"x": 0}, {"x": None}, {"x": value}], schema={"x": kind})
            self.assertEqual(self.path.read_bytes(), original)
        # In-range numbers, including the type boundaries, still round-trip.
        rows = [
            {"a": -(1 << 31), "b": (1 << 63) - 1, "c": 2.5, "d": 3},
            {"a": (1 << 31) - 1, "b": None, "c": None, "d": -1},
        ]
        Parquet.save(self.path, rows, schema={"a": "int32", "b": "int64", "c": "float32", "d": "float64"})
        self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_writer_enforces_physical_schema_depth_before_replacing_destination(self):
        spec, value = {"item": "int32"}, {"item": 7}
        for _ in range(15):
            spec, value = [spec], [value]
        rows = [{"x": value}]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                Parquet.save(self.path, rows, schema={"x": spec})
                self.assertEqual(Parquet.load(self.path).collect(), rows)
                original = self.path.read_bytes()

                with self.assertRaisesRegex(ValueError, "Parquet schema nested too deeply"):
                    Parquet.save(self.path, [{"outer": rows[0]}], schema={"outer": {"x": spec}})
                self.assertEqual(self.path.read_bytes(), original)

    def test_failed_writer_closes_the_pass_it_opened_over_its_source(self):
        # A failed save must release the source pass it opened (a Parquet source
        # keeps its file descriptor and mapping open) before the error reaches
        # the caller, not when the traceback holding its frame is discarded.
        source = self.path.with_name("source.parquet")
        Parquet.save(source, ({"x": n} for n in range(64)), schema={"x": "int64"}, row_group_size=8)
        closed = []

        def rows():
            try:
                with closing(iter(Parquet.load(source))) as cursor:
                    for row in cursor:
                        yield row if row["x"] < 20 else {"x": "bad"}
            finally:
                closed.append(True)

        for name, backend in backends():
            closed.clear()
            with self.subTest(backend=name), backend:
                try:
                    Parquet.save(self.path, Dataset(rows), schema={"x": "int64"}, row_group_size=8)
                except TypeError as exc:
                    # The traceback still references the save frame here, as it
                    # does for a caller that logs, retries or re-raises.
                    self.assertIn("Expected integers for x", str(exc))
                    self.assertEqual(closed, [True])
                else:
                    self.fail("save accepted a string for an int64 field")
                self.assertFalse(self.path.exists())

        # A caller-owned iterator stays usable after a failed save.
        own = iter([{"x": 1}, {"x": "bad"}, {"x": 3}, {"x": 4}])
        with self.assertRaises(TypeError):
            Parquet.save(self.path, own, schema={"x": "int64"}, row_group_size=2)
        self.assertEqual(list(own), [{"x": 3}, {"x": 4}])

    def test_writer_rejects_oversized_footer_without_replacing_destination(self):
        rows = [{"id": n} for n in range(3)]
        schema = {"id": "int64"}
        # The footer and schema cost 12 items, and each row group costs 18.
        with patch.object(_compact, "MAX_METADATA_ITEMS", 48):
            Parquet.save(self.path, rows[:2], schema=schema, row_group_size=1)
            original = self.path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Oversized compact metadata"):
                Parquet.save(self.path, rows, schema=schema, row_group_size=1)
            self.assertEqual(self.path.read_bytes(), original)

        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), rows[:2])

    def test_nested_group_budget_matches_full_footer(self):
        schema = {"id": "int64", "tags": ["int32"]}
        rows = [{"id": i, "tags": list(range(i))} for i in range(7)]
        with patch.object(_compact, "encode", wraps=_compact.encode) as encode:
            Parquet.save(self.path, rows, schema=schema, row_group_size=2)
        footer = encode.call_args.args[0]
        limit = _compact.MAX_METADATA_ITEMS
        cost = limit - _compact.remaining_items(footer, limit)
        with patch.object(_compact, "MAX_METADATA_ITEMS", cost):
            Parquet.save(self.path, rows, schema=schema, row_group_size=2)
        original = self.path.read_bytes()
        with patch.object(_compact, "MAX_METADATA_ITEMS", cost - 1):
            with self.assertRaisesRegex(ValueError, "Oversized compact metadata"):
                Parquet.save(self.path, rows, schema=schema, row_group_size=2)
        self.assertEqual(self.path.read_bytes(), original)

    def test_writer_enforces_encoded_footer_byte_limit(self):
        rows = [{"text": "first"}]
        schema = {"text": "string"}
        Parquet.save(self.path, rows, schema=schema)
        original = self.path.read_bytes()
        footer_size = int.from_bytes(original[-8:-4], "little")

        with patch("datashoal.parquet._MAX_FOOTER_BYTES", footer_size):
            Parquet.save(self.path, rows, schema=schema)
            self.assertEqual(Parquet.load(self.path).collect(), rows)
        with patch("datashoal.parquet._MAX_FOOTER_BYTES", footer_size - 1):
            with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
                Parquet.save(self.path, rows, schema=schema)
        self.assertEqual(self.path.read_bytes(), original)

    def test_take_only_assembles_requested_rows(self):
        rows = [{"id": n, "ids": [n, None]} for n in range(4_096)]
        Parquet.save(self.path, rows, schema={"id": "int64", "ids": ["int64"]}, row_group_size=len(rows))
        data = Parquet.load(self.path)
        with patch.object(parquet.codec, "records", wraps=parquet.codec.records) as records:
            self.assertEqual(data.take(1), rows[:1])
        self.assertEqual([call.args[2:] for call in records.call_args_list], [(0, 1)])
        self.assertEqual(list(data), rows)
        self.assertEqual(list(data.batches(512)), [rows[i : i + 512] for i in range(0, len(rows), 512)])

    def test_take_only_assembles_requested_nested_rows(self):
        module = _jit.native()
        schema = {"chat": [{"role": "string", "text": "string"}]}
        rows = [{"chat": [{"role": "user", "text": str(n)}, {"role": "assistant", "text": "ok"}]}
                for n in range(64)]
        for name, inputs, expected_levels in (
            ("dense_lists", rows, 4),
            ("list_column", [{"chat": None}, *rows], 3),
        ):
            with self.subTest(assembler=name):
                Parquet.save(self.path, inputs, schema=schema, row_group_size=len(inputs))
                with patch.object(module, name, wraps=getattr(module, name)) as assemble:
                    self.assertEqual(Parquet.load(self.path).take(2), inputs[:2])
                self.assertEqual([len(call.args[0]) for call in assemble.call_args_list], [expected_levels])

    def _write_levels(self, schema, reps, defs):
        """Write one leaf with explicit levels; each present slot holds 7."""
        (leaf,) = parquet._paths(parquet._writer_node("schema", schema, 0))
        maximum = sum(node.repetition != 0 for node in leaf)
        column = (list(reps), list(defs), [7] * list(defs).count(maximum))
        with patch.object(parquet, "_shred", lambda *args: iter([column])):
            Parquet.save(self.path, [{}] * list(reps).count(0), schema=schema)

    def test_repetition_must_continue_a_list_that_holds_an_entry(self):
        # A repeated entry continues the list its predecessor opened. An empty
        # list (here definition 1 of x: [int64?]) or a missing one has no entry
        # to continue, and the continuation itself must define the list.
        cases = (
            ({"x": ["int64"]}, (0, 1), (1, 3)),
            ({"x": ["int64"]}, (0, 1), (3, 0)),
            ({"x": ["int64"]}, (0, 1), (0, 2)),
            ({"x": [["int64"]]}, (0, 2), (3, 5)),
            ({"x": [["int64"]]}, (0, 1), (1, 3)),
        )
        for schema, reps, defs in cases:
            self._write_levels(schema, reps, defs)
            for name, backend in backends():
                with self.subTest(schema=schema, defs=defs, backend=name), backend:
                    with self.assertRaisesRegex(ValueError, "Inconsistent Parquet"):
                        Parquet.load(self.path).collect()
                    with self.assertRaisesRegex(ValueError, "Inconsistent Parquet"):
                        list(Parquet.load(self.path))
        # Valid neighbours: a null element continues a list, and a list with
        # entries may follow an empty one.
        for reps, defs, expected in (
            ((0, 1), (2, 3), [{"x": [None, 7]}]),
            ((0, 0, 1), (1, 3, 3), [{"x": []}, {"x": [7, 7]}]),
        ):
            self._write_levels({"x": ["int64"]}, reps, defs)
            for name, backend in backends():
                with self.subTest(defs=defs, backend=name), backend:
                    self.assertEqual(Parquet.load(self.path).collect(), expected)
                    self.assertEqual(list(Parquet.load(self.path)), expected)

    def _write_tree(self, root, columns, count):
        """Write one row group for an explicit schema tree with explicit leaf levels and values."""
        with patch.object(parquet, "_writer_node", lambda *args: root), patch.object(
            parquet, "_shred", lambda *args: iter(columns)
        ):
            Parquet.save(self.path, [{}] * count, schema={"unused": "int32"}, row_group_size=count)

    def test_list_whose_repeated_group_holds_one_repeated_field_keeps_that_group(self):
        # LogicalTypes.md LIST backward-compatibility rule 3: when the repeated
        # field is a group with one repeated field, the repeated group is the
        # element type. Expected rows are PyArrow 26 reading the same file.
        Node = parquet.Node
        e = Node("e", 2, 1, "")
        root = Node("schema", 0, None, "", (Node("a", 1, None, "list", (Node("list", 2, None, "", (e,)),)),))
        # Rows: a = [{e: [1, 2]}, {e: [3]}], a = [{e: []}], a = None.
        self._write_tree(root, [([0, 2, 1, 0, 0], [3, 3, 3, 2, 0], [1, 2, 3])], 3)
        expected = [{"a": [{"e": [1, 2]}, {"e": [3]}]}, {"a": [{"e": []}]}, {"a": None}]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual(list(Parquet.load(self.path)), expected)
                self.assertEqual(Parquet.load(self.path).take(1), expected[:1])

    def test_top_level_repeated_group_with_nested_group(self):
        # LogicalTypes.md: an unannotated repeated field is a required list of
        # its type, here a list of structs that contain a struct. Expected rows
        # are PyArrow 26 reading the same file.
        Node = parquet.Node
        bar = Node("bar", 1, None, "", (Node("x", 1, 1, ""),))
        root = Node("schema", 0, None, "", (Node("foo", 2, None, "", (bar,)), Node("id", 0, 1, "")))
        foo = ([0, 1, 0, 0], [3, 1, 0, 2], [1])
        self._write_tree(root, [foo, ([0, 0, 0], [0, 0, 0], [10, 11, 12])], 3)
        expected = [
            {"foo": [{"bar": {"x": 1}}, {"bar": None}], "id": 10},
            {"foo": [], "id": 11},
            {"foo": [{"bar": {"x": None}}], "id": 12},
        ]
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual(list(Parquet.load(self.path)), expected)
                self.assertEqual(Parquet.load(self.path, columns=["foo"]).take(1), [{"foo": expected[0]["foo"]}])

    def test_native_list_column_rejects_continuing_an_empty_list(self):
        module = _jit.native()
        # Levels for x: [int64?] with an optional x, where definition 1 is an empty list.
        with self.assertRaisesRegex(ValueError, "Inconsistent Parquet LIST levels"):
            module.list_column((0, 1), ((1, 3),), ((7,),), (), (3,), 1, 2)
        with self.assertRaisesRegex(ValueError, "Inconsistent Parquet LIST levels"):
            module.list_column((0, 1), ((1, 4), (1, 4)), ((7,), (7,)), ("a", "b"), (4, 4), 1, 3)
        self.assertEqual(module.list_column((0, 1), ((2, 3),), ((7,),), (), (3,), 1, 2), [[None, 7]])

    def test_sibling_leaves_must_agree_on_their_shared_ancestors(self):
        # Leaves under one group describe the same group instances. Each leaf's
        # levels must agree with its siblings' on whether the shared groups and
        # lists exist and how many entries they hold.
        def write(schema, columns):
            with patch.object(parquet, "_shred", lambda *args: iter(columns)):
                Parquet.save(self.path, [{}], schema=schema)

        nested = {"s": {"a": ["int32"], "b": "int32"}}
        chat = {"m": [{"role": "string", "content": "string"}]}
        pair = {"p": {"x": "int32", "y": "int32"}}
        cases = (
            # s is null for a but present for b, and the reverse.
            (nested, [([0], [0], []), ([0], [2], [5])]),
            (nested, [([0], [4], [7]), ([0], [0], [])]),
            (pair, [([0], [2], [1]), ([0], [0], [])]),
            # m is null for role but an empty list for content.
            (chat, [([0], [0], []), ([0], [1], [])]),
            # role holds an element where content's list is empty.
            (chat, [([0], [4], ["u"]), ([0], [1], [])]),
            # role holds two elements and content one.
            (chat, [([0, 1], [4, 4], ["u", "v"]), ([0], [4], ["c"])]),
        )
        for schema, columns in cases:
            write(schema, columns)
            for name, backend in backends():
                with self.subTest(schema=schema, columns=columns, backend=name), backend:
                    with self.assertRaisesRegex(ValueError, "Inconsistent Parquet"):
                        Parquet.load(self.path).collect()
                    with self.assertRaisesRegex(ValueError, "Inconsistent Parquet"):
                        list(Parquet.load(self.path))
        # Siblings may differ below their shared ancestors.
        for schema, columns, expected in (
            (nested, [([0, 1], [4, 3], [7]), ([0], [1], [])], [{"s": {"a": [7, None], "b": None}}]),
            (nested, [([0], [1], []), ([0], [2], [5])], [{"s": {"a": None, "b": 5}}]),
            (chat, [([0], [4], ["u"]), ([0], [3], [])], [{"m": [{"role": "u", "content": None}]}]),
            (pair, [([0], [1], []), ([0], [2], [3])], [{"p": {"x": None, "y": 3}}]),
        ):
            write(schema, columns)
            for name, backend in backends():
                with self.subTest(schema=schema, columns=columns, backend=name), backend:
                    self.assertEqual(Parquet.load(self.path).collect(), expected)
                    self.assertEqual(list(Parquet.load(self.path)), expected)

    def test_wide_parquet_projection_preserves_requested_order(self):
        schema = {f"value_{i}": "int32" for i in range(200)}
        rows = [{key: i for i, key in enumerate(schema)}]
        columns = list(reversed(schema))[::2]
        Parquet.save(self.path, rows, schema=schema)
        actual = Parquet.load(self.path, columns=columns).collect()
        self.assertEqual(list(actual[0]), columns)
        self.assertEqual(actual, [{key: rows[0][key] for key in columns}])

    def test_prefix_does_not_schedule_later_row_groups(self):
        rows = [{"id": n, "blob": b"x" * (512 << 10)} for n in range(12)]
        Parquet.save(self.path, rows, schema={"id": "int64", "blob": "binary"}, row_group_size=1)
        data = Parquet.load(self.path, columns=["id"])
        with patch.object(parquet, "_reader_pool", side_effect=AssertionError("unexpected prefetch")):
            self.assertEqual(data.take(1), [{"id": 0}])
            self.assertEqual(data.take(2), [{"id": 0}, {"id": 1}])
            with closing(data.batches(1)) as batches:
                self.assertEqual(next(batches), [{"id": 0}])

        submit = ThreadPoolExecutor.submit
        scheduled = []

        def record_submission(pool, fn, group):
            scheduled.append(group)
            return submit(pool, fn, group)

        with patch.object(ThreadPoolExecutor, "submit", record_submission):
            self.assertEqual(data.take(10), [{"id": n} for n in range(10)])
        self.assertLessEqual(len(scheduled), 9)

    def test_flat_multi_page_groups_stream_pages_without_per_row_events(self):
        small = [
            {
                "id": None if i % 7 == 3 else i,
                "text": None if i % 5 == 1 else f"w{i % 4}",
                "flag": i % 3 == 0,
                "score": i / 4,
            }
            for i in range(40)
        ]
        large = [{"v": None if i % 9 == 0 else i % 8} for i in range(70_000)]
        for fixture, expected, projection in (
            (PYARROW_FLAT_MULTI_PAGE, small, ["score", "id"]),
            (PYARROW_FLAT_LARGE_GROUP, large, ["v"]),
        ):
            self.path.write_bytes(base64.b64decode(fixture))
            projected = [{name: row[name] for name in projection} for row in expected]
            size = len(expected)
            # Flat rows never need the per-row event assembler, however the pages split.
            with self.subTest(rows=size), patch.object(
                parquet, "_events_from_pages", side_effect=AssertionError("per-row event assembly")
            ):
                data = Parquet.load(self.path)
                self.assertEqual(data.collect(), expected)
                self.assertEqual(list(data), expected)
                self.assertEqual(list(data.batches(7)), [expected[i : i + 7] for i in range(0, size, 7)])
                for count in (1, 5, 25, 31, 20_001, size, size + 1):
                    self.assertEqual(data.take(count), expected[:count])
                self.assertEqual(Parquet.load(self.path, columns=projection).collect(), projected)
                self.assertEqual(list(Parquet.load(self.path, columns=projection)), projected)
            with self.subTest(rows=size, backend="oracle"), python_oracles():
                self.assertEqual(Parquet.load(self.path).collect(), expected)
                self.assertEqual(Parquet.load(self.path).take(31), expected[:31])

    @staticmethod
    def _recut_pages(seed):
        """Wrap parquet._pages so each leaf's pages split at uneven points, including inside rows."""
        rng = random.Random(seed)
        decode = parquet._pages

        def pages(*args, **kwargs):
            for reps, defs, values, maximum in decode(*args, **kwargs):
                reps, defs, values = bytes(reps), bytes(defs), tuple(values)
                level = value = 0
                while level < len(reps):
                    stop = min(len(reps), level + rng.choice((1, 2, 3, 997, 4099)))
                    count = defs.count(maximum, level, stop)
                    yield reps[level:stop], defs[level:stop], values[value : value + count], maximum
                    level, value = stop, value + count

        return patch.object(parquet, "_pages", pages)

    def test_nested_multi_page_groups_use_the_native_assembler(self):
        # PyArrow caps pages at 1 MiB and 20,000 rows, and V1 pages can split a repeated row.
        # A large group of list columns must not fall back to per-row Python assembly.
        rng = random.Random(11)
        rows = [
            {
                "id": i,
                "tags": None if i % 11 == 0 else [None if j % 4 == 1 else j for j in range(i % 5)],
                "messages": [
                    {"role": "user" if j % 2 else None, "content": None if i % 13 == j else f"m{i}"}
                    for j in range(rng.randrange(4))
                ],
            }
            for i in range(70_000)
        ]
        schema = {"id": "int64", "tags": ["int32"], "messages": [{"role": "string", "content": "string"}]}
        Parquet.save(self.path, rows, schema=schema, row_group_size=len(rows))
        size = len(rows)
        projection = ["messages", "id"]
        projected = [{name: row[name] for name in projection} for row in rows]
        with self._recut_pages(3), patch.object(
            parquet, "_insert", side_effect=AssertionError("per-row event assembly")
        ):
            data = Parquet.load(self.path)
            self.assertEqual(data.collect(), rows)
            self.assertEqual(list(data), rows)
            self.assertEqual(list(data.batches(4099)), [rows[i : i + 4099] for i in range(0, size, 4099)])
            for count in (1, 2, 1023, 1024, 1025, 8193, size, size + 1):
                self.assertEqual(data.take(count), rows[:count])
            self.assertEqual(Parquet.load(self.path, columns=projection).collect(), projected)
            self.assertEqual(
                Parquet.load(self.path, columns=["tags"]).take(5000),
                [{"tags": row["tags"]} for row in rows[:5000]],
            )

    def test_nested_multi_page_groups_reject_inconsistent_row_counts(self):
        # A list chunk holding more or fewer rows than its group, or siblings that disagree.
        for schema, columns, count in (
            ({"a": ["int32"]}, [([0, 1, 0, 0], [3, 3, 1, 3], [1, 2, 3])], 2),
            ({"a": ["int32"]}, [([0, 1, 1], [3, 3, 3], [1, 2, 3])], 2),
            (
                {"a": [{"x": "int32", "y": "int32"}]},
                [([0, 1, 0], [4, 4, 4], [1, 2, 3]), ([0, 1, 0, 0], [4, 4, 1, 4], [4, 5, 6])],
                2,
            ),
        ):
            with patch.object(parquet, "_shred", lambda *args: iter(columns)):
                Parquet.save(self.path, [{}] * count, schema=schema)
            for label, context in backends():
                with self.subTest(columns=columns, backend=label), context, self._recut_pages(5):
                    with self.assertRaisesRegex(ValueError, "Parquet"):
                        Parquet.load(self.path).collect()
                    with self.assertRaisesRegex(ValueError, "Parquet"):
                        list(Parquet.load(self.path))

    def test_struct_columns_without_lists_use_the_native_assembler(self):
        # Top-level struct columns (HF "meta"/"metadata" fields) hold no repeated
        # node, so every leaf has one level per row. They must not fall back to
        # per-row Python event assembly, in single-page or multi-page groups.
        rows = [
            {
                "id": i,
                "meta": None if i % 7 == 0 else {
                    "source": None if i % 5 == 0 else f"s{i % 50}",
                    "score": i / 4,
                    "inner": None if i % 3 == 0 else {"ok": i % 2 == 0, "n": None if i % 11 == 0 else i},
                },
                "pair": {"x": i, "y": None if i % 4 == 0 else -i},
            }
            for i in range(30_000)
        ]
        schema = {
            "id": "int64",
            "meta": {"source": "string", "score": "float64", "inner": {"ok": "bool", "n": "int64"}},
            "pair": {"x": "int32", "y": "int32"},
        }
        size = len(rows)
        projected = [{"pair": row["pair"], "id": row["id"]} for row in rows]
        for group_size in (size, 4096):
            Parquet.save(self.path, rows, schema=schema, row_group_size=group_size)
            for recut in (False, True):
                with self.subTest(group_size=group_size, recut=recut), (
                    self._recut_pages(7) if recut else nullcontext()
                ), patch.object(parquet, "_insert", side_effect=AssertionError("per-row event assembly")):
                    data = Parquet.load(self.path)
                    self.assertEqual(data.collect(), rows)
                    self.assertEqual(list(data), rows)
                    self.assertEqual(list(data.batches(4099)), [rows[i : i + 4099] for i in range(0, size, 4099)])
                    for count in (1, 2, 1023, 1024, 1025, 4097, 8193, size, size + 1):
                        self.assertEqual(data.take(count), rows[:count])
                    self.assertEqual(Parquet.load(self.path, columns=["pair", "id"]).collect(), projected)
                    self.assertEqual(
                        Parquet.load(self.path, columns=["meta"]).take(5000),
                        [{"meta": row["meta"]} for row in rows[:5000]],
                    )

    def test_flat_column_value_count_must_match_its_row_group(self):
        # A flat chunk declaring more values than its row group has no row to hold them.
        column = ([0, 0, 0], [1, 1, 1], [7, 7, 7])
        with patch.object(parquet, "_shred", lambda *args: iter([column])):
            Parquet.save(self.path, [{}] * 2, schema={"x": "int64"})
        for label, context in backends():
            with self.subTest(backend=label), context:
                with self.assertRaisesRegex(ValueError, "Parquet column"):
                    Parquet.load(self.path).collect()
                with self.assertRaisesRegex(ValueError, "Parquet column"):
                    list(Parquet.load(self.path))

    def test_crc(self):
        data = bytearray(base64.b64decode(PARQUET))
        # Flip a literal in the first dictionary payload.
        i = data.index("α".encode())
        data[i] ^= 1
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "CRC"):
            list(load(self.path, type="dataset"))

    def test_gzip_parquet_page_can_have_multiple_members(self):
        self.path.write_bytes(base64.b64decode(GZIP_MULTI_MEMBER))
        self.assertEqual(Parquet.load(self.path).collect(), [{"id": 41}, {"id": 42}])

    def test_zstd_parquet_page_can_have_multiple_frames(self):
        try:
            from compression import zstd
        except ImportError:
            self.skipTest("requires compression.zstd")
        self.path.write_bytes(base64.b64decode(ZSTD_MULTI_FRAME))
        self.assertEqual(Parquet.load(self.path).collect(), [{"id": 41}, {"id": 42}])
        self.check_framed_decompression(zstd.compress, 6)

    def test_gzip_framed_decompression_remains_bounded(self):
        import gzip

        self.check_framed_decompression(gzip.compress, 2)

    def check_framed_decompression(self, compress, codec):
        packed = compress(b"ab") + compress(b"cd")
        self.assertEqual(parquet._decompress(packed, codec, 4), b"abcd")
        for compressed, size in ((packed, 3), (packed[:-1], 4)):
            with self.subTest(codec=codec, size=size), self.assertRaises(ValueError):
                parquet._decompress(compressed, codec, size)
        # Corrupt the codec stream itself, in the first frame and in a later one.
        first, second = compress(b"ab"), compress(b"cd")
        corrupt = {2: b"\x1f\x8b\x08" + bytes(7) + b"\xff", 6: b"\x28\xb5\x2f\xfd\xff" + bytes(8)}[codec]
        for compressed in (corrupt + second, first + corrupt):
            with self.subTest(codec=codec, corrupt=compressed.hex()), self.assertRaises(ValueError):
                parquet._decompress(compressed, codec, 4)

    def test_malformed_metadata_and_page_headers_raise_value_error(self):
        def entries(fields):
            # Re-encode decoded compact fields; DataShoal footers hold no booleans.
            def kind(value):
                if isinstance(value, int):
                    return _compact.I64, value
                if isinstance(value, bytes):
                    return _compact.BINARY, value
                if isinstance(value, dict):
                    return _compact.STRUCT, entries(value)
                item = kind(value[0])[0] if value else _compact.I32
                return _compact.LIST, (item, [kind(v)[1] for v in value])
            return [(number, *kind(value)) for number, value in sorted(fields.items())]

        Parquet.save(self.path, [{"id": 1}, {"id": 2}], schema={"id": "int64"})
        original = self.path.read_bytes()
        size = int.from_bytes(original[-8:-4], "little")
        footer = _compact.fields(io.BytesIO(original[-8 - size : -8]))
        header_end = 4 + len(_compact.encode(entries(_compact.fields(io.BytesIO(original[4:])))))
        header = _compact.fields(io.BytesIO(original[4:header_end]))

        def build(footer_edit=None, header_edit=None):
            meta, head = copy.deepcopy(footer), copy.deepcopy(header)
            if header_edit is not None:
                header_edit(head)
            encoded = _compact.encode(entries(head))
            chunk = meta[4][0][1][0][3]
            chunk[7] += len(encoded) - (header_end - 4)
            if footer_edit is not None:
                footer_edit(meta)
            body = b"PAR1" + encoded + original[header_end : len(original) - 8 - size]
            raw = _compact.encode(entries(meta))
            return body + raw + pack("<I4s", len(raw), b"PAR1")

        self.path.write_bytes(build())
        self.assertEqual(Parquet.load(self.path).collect(), [{"id": 1}, {"id": 2}])
        chunk = lambda meta: meta[4][0][1][0][3]
        cases = {
            "missing total rows": lambda meta: meta.pop(3),
            "non-struct group": lambda meta: meta.update({4: [7]}),
            "missing group size": lambda meta: meta[4][0].pop(2),
            "missing group row count": lambda meta: meta[4][0].pop(3),
            "group size not an integer": lambda meta: meta[4][0].update({2: b"x"}),
            "group row count not an integer": lambda meta: meta[4][0].update({3: b"x"}),
            "non-struct column chunk": lambda meta: meta[4][0].update({1: [7]}),
            "wrong total rows": lambda meta: meta.update({3: 3}),
            "wrong group size": lambda meta: meta[4][0].update({2: 0}),
            "too few column values": lambda meta: chunk(meta).update({5: 1}),
            "negative uncompressed size": lambda meta: chunk(meta).update({6: -1}),
            "missing row groups": lambda meta: meta.pop(4),
            "row group columns not a list": lambda meta: meta[4][0].update({1: 7}),
            "schema name not bytes": lambda meta: meta[2][1].update({4: 7}),
            "schema children not an integer": lambda meta: meta[2][0].update({5: b"x"}),
            "invalid optional dictionary offset": lambda meta: chunk(meta).update({11: b"x"}),
            "non-struct column metadata": lambda meta: meta[4][0][1][0].update({3: 7}),
            "compressed size not an integer": lambda meta: chunk(meta).update({7: {1: 1}}),
        }
        for field in (1, 3, 4, 5, 6, 7, 9):
            cases[f"missing column metadata field {field}"] = lambda meta, key=field: chunk(meta).pop(key)
        headers = {
            "missing page type": lambda head: head.pop(1),
            "invalid optional CRC": lambda head: head.update({4: b"x"}),
            "missing data page header": lambda head: head.pop(5),
            "page value count not an integer": lambda head: head[5].update({1: b"x"}),
        }
        variants = [(name, build(footer_edit=edit)) for name, edit in cases.items()]
        variants += [(name, build(header_edit=edit)) for name, edit in headers.items()]
        # A footer cut before its final stop byte; the native reader reports EOFError.
        variants.append(("truncated footer", original[:-9] + pack("<I4s", size - 1, b"PAR1")))
        for name, data in variants:
            self.path.write_bytes(data)
            for label, backend in backends():
                with self.subTest(name, backend=label), backend:
                    with self.assertRaises(ValueError):
                        Parquet.load(self.path).collect()
                    with self.assertRaises(ValueError):
                        list(Parquet.load(self.path))

    def test_column_chunks_cannot_share_byte_ranges(self):
        # A footer entry costs a few dozen bytes, so references to one
        # compressed page would make every reference decode it again.
        def entries(fields):
            def kind(value):
                if isinstance(value, int):
                    return _compact.I64, value
                if isinstance(value, bytes):
                    return _compact.BINARY, value
                if isinstance(value, dict):
                    return _compact.STRUCT, entries(value)
                item = kind(value[0])[0] if value else _compact.I32
                return _compact.LIST, (item, [kind(v)[1] for v in value])
            return [(number, *kind(value)) for number, value in sorted(fields.items())]

        Parquet.save(self.path, [{"a": 1, "b": 2}], schema={"a": "int32", "b": "int32"})
        original = self.path.read_bytes()
        size = int.from_bytes(original[-8:-4], "little")
        body, footer = original[: -8 - size], _compact.fields(io.BytesIO(original[-8 - size : -8]))

        def build(edit):
            meta = copy.deepcopy(footer)
            edit(meta)
            raw = _compact.encode(entries(meta))
            return body + raw + pack("<I4s", len(raw), b"PAR1")

        def repeat_group(meta):
            meta[4].append(copy.deepcopy(meta[4][0]))
            meta[3] *= 2

        def share_column(meta):
            first, second = (chunk[3] for chunk in meta[4][0][1])
            second.update({7: first[7], 9: first[9]})

        def widen_column(meta):
            meta[4][0][1][0][3][7] += 1

        self.path.write_bytes(build(lambda meta: None))
        self.assertEqual(Parquet.load(self.path).collect(), [{"a": 1, "b": 2}])

        def swap_offsets(meta):
            first, second = (chunk[3] for chunk in meta[4][0][1])
            first[9], second[9] = second[9], first[9]

        self.path.write_bytes(build(swap_offsets))
        for label, backend in backends():
            with self.subTest(name="disjoint reversed chunks", backend=label), backend:
                self.assertEqual(Parquet.load(self.path).collect(), [{"a": 2, "b": 1}])
                self.assertEqual([v for b in Parquet.load_buffers(self.path, "a") for v in b], [2])

        for name, edit in (("row groups", repeat_group), ("columns", share_column), ("overlap", widen_column)):
            self.path.write_bytes(build(edit))
            for label, backend in backends():
                with self.subTest(name, backend=label), backend:
                    # The footer is rejected before the first page is decoded.
                    with patch.object(parquet, "_pages", side_effect=AssertionError("decoded")):
                        for read in (
                            lambda: Parquet.load(self.path).take(1),
                            lambda: Parquet.load(self.path, columns=["a"]).collect(),
                            lambda: list(Parquet.load_buffers(self.path, "a")),
                        ):
                            with self.assertRaisesRegex(ValueError, "column chunk extents"):
                                read()

    def test_writer_prepares_column_layouts_once_per_file(self):
        rows = [{"id": i, "tags": [i, None] if i % 2 else []} for i in range(9)]
        schema = {"id": "int64", "tags": ["int32"]}
        for compression in ("none", "gzip"):
            with patch.object(parquet, "_column_layout", wraps=parquet._column_layout) as layout:
                Parquet.save(self.path, rows, schema=schema, row_group_size=2, compression=compression)
            self.assertEqual(layout.call_count, 2)
            self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_compact_writer_varint_boundaries_and_size_budget(self):
        values = [0, 63, -64, 64, -65, 8191, -8192, 8192, -(1 << 63), (1 << 63) - 1]
        for length in (14, 15, 127, 128):
            fields = [
                (1, _compact.LIST, (_compact.I64, values + [0] * (length - len(values)))),
                (2, _compact.BINARY, b"x" * length),
            ]
            encoded = _compact.encode(fields)
            decoded = _compact.fields(io.BytesIO(encoded))
            self.assertEqual(decoded, {1: fields[0][2][1], 2: fields[1][2]})
            self.assertEqual(_compact.encode(fields, max_bytes=len(encoded)), encoded)
            with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
                _compact.encode(fields, max_bytes=len(encoded) - 1)

    def test_compact_list_header_lengths(self):
        for count, header in (
            (0, b"\x05"), (14, b"\xe5"), (15, b"\xf5\x0f"),
            (127, b"\xf5\x7f"), (128, b"\xf5\x80\x01"),
        ):
            fields = [(1, _compact.LIST, (_compact.I32, [0] * count))]
            expected = b"\x19" + header + bytes(count) + b"\0"
            self.assertEqual(_compact.encode(fields, max_bytes=len(expected)), expected)
            with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
                _compact.encode(fields, max_bytes=len(expected) - 1)

    def test_compact_binary_path_length_boundaries(self):
        names = [b"", b"x" * 127, b"y" * 128]
        fields = [(1, _compact.LIST, (_compact.BINARY, names))]
        expected = b"\x19\x38\x00\x7f" + names[1] + b"\x80\x01" + names[2] + b"\0"
        self.assertEqual(_compact.encode(fields, max_bytes=len(expected)), expected)
        self.assertEqual(_compact.fields(io.BytesIO(expected)), {1: names})
        with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
            _compact.encode(fields, max_bytes=len(expected) - 2)

    def test_compact_scalar_fields_match_zigzag_varints(self):
        for kind in (_compact.I16, _compact.I32, _compact.I64):
            for value in (-8193, -8192, -65, -64, 0, 63, 64, 8191, 8192):
                fields = [(1, kind, value), (17, kind, value)]
                payload = _compact.varint((value << 1) ^ (value >> 63))
                expected = bytes([16 + kind]) + payload + bytes([kind, 34]) + payload + b"\0"
                self.assertEqual(_compact.encode(fields, max_bytes=len(expected)), expected)
                with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
                    _compact.encode(fields, max_bytes=len(expected) - 2)

    def test_plain_rle_list_matches_generic_encoding_and_limit(self):
        fields = [(2, _compact.LIST, _compact.PLAIN_RLE)]
        generic = [(2, _compact.LIST, (_compact.I32, [0, 3]))]
        expected = _compact.encode(generic)
        self.assertEqual(_compact.encode(fields, max_bytes=len(expected)), expected)
        with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
            _compact.encode(fields, max_bytes=len(expected) - 2)

    def test_compact_struct_list_matches_canonical_integer_bytes(self):
        values = [0, 63, -64, 64, -65, 8191, -8192, 8192, -8193]
        groups = [[(1, _compact.I64, n)] for n in values]
        fields = [(1, _compact.LIST, (_compact.STRUCT, groups))]
        expected = bytearray(b"\x19\x9c")
        for n in values:
            expected.extend(b"\x16" + _compact.varint((n << 1) ^ (n >> 63)) + b"\0")
        expected.append(0)
        self.assertEqual(_compact.encode(fields, max_bytes=len(expected)), expected)
        with self.assertRaisesRegex(ValueError, "Oversized compact metadata bytes"):
            _compact.encode(fields, max_bytes=len(expected) - 3)

    def test_compact_budget_counts_nested_column_metadata(self):
        fields = [
            (1, _compact.I64, 3),
            (2, _compact.LIST, (_compact.STRUCT, [
                [(1, _compact.I32, 1), (2, _compact.LIST, (_compact.I32, [0, 3]))],
                [(1, _compact.I32, 2)],
            ])),
        ]
        # Two root fields, two list members, three child fields and two encodings.
        self.assertEqual(_compact.remaining_items(fields, 9), 0)
        with self.assertRaisesRegex(ValueError, "Oversized compact metadata"):
            _compact.remaining_items(fields, 8)

    def test_dense_groups_reuse_definition_prefix_between_nullable_groups(self):
        rows = [{"id": n} for n in (1, 2, None, 3, 4)]
        for compression in ("none", "gzip"):
            with patch.object(parquet, "_column_levels", wraps=parquet._column_levels) as levels:
                Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=2,
                             compression=compression)
            self.assertEqual(levels.call_count, 1)
            self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_numeric_packer_reuses_only_matching_shapes(self):
        for fmt in ("i", "q", "f", "d"):
            for values in ((), (1,), (1, -2, 3)):
                packer = parquet._numeric_packer(len(values), fmt)
                self.assertIs(packer, parquet._numeric_packer(len(values), fmt))
                self.assertEqual(packer(*values), pack(f"<{len(values)}{fmt}", *values))

    def test_plain_header_reuse_preserves_counts_and_sizes(self):
        for count, raw, packed in ((10, 80, 80), (9, 80, 80), (9, 80, 30), (9, 75, 30)):
            data = parquet._plain_header(count, raw, packed)
            self.assertIs(data, parquet._plain_header(count, raw, packed))
            header = _compact.fields(io.BytesIO(data))
            self.assertEqual((header[5][1], header[2], header[3]), (count, raw, packed))

    def test_dense_writer_prefix_tracks_variable_payload_sizes(self):
        rows = [{"payload": value} for value in (b"a", b"abcdef", b"b", b"", None)]
        schema = {"payload": "binary"}
        with patch.object(parquet, "_dense_page_prefix", wraps=parquet._dense_page_prefix) as prefix:
            Parquet.save(self.path, rows, schema=schema, row_group_size=1)
        self.assertEqual([call.args for call in prefix.call_args_list], [(1, 5), (1, 10), (1, 5), (1, 4)])
        for label, backend in backends():
            with self.subTest(backend=label), backend:
                self.assertEqual(Parquet.load(self.path).collect(), rows)

    def test_writer_rejects_a_gzip_page_past_its_packed_limit(self):
        schema = {"payload": "binary"}
        original = [{"payload": b"original"}]
        Parquet.save(self.path, original, schema=schema)
        before = self.path.read_bytes()
        with patch.object(parquet, "_MAX_PAGE_BYTES", 32):
            with self.assertRaisesRegex(ValueError, "packed page"):
                Parquet.save(self.path, [{"payload": bytes(range(20))}], schema=schema, compression="gzip")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(Parquet.load(self.path).collect(), original)

    def test_projection_worker_threshold_counts_selected_columns(self):
        rows = [{"id": n, "payload": bytes(64 << 10)} for n in range(80)]
        Parquet.save(self.path, rows, schema={"id": "int32", "payload": "binary"}, row_group_size=1)
        with patch.object(parquet, "_reader_pool", side_effect=AssertionError("unexpected prefetch")):
            result = Parquet.load(self.path, columns=["id"]).collect()
        self.assertEqual(result, [{"id": n} for n in range(len(rows))])

    def test_required_numeric_buffers_validate_absent_levels(self):
        path = (parquet.Node("id", 0, 2, ""),)
        for repetition, definition in ((0, 0), (1, 0), (0, 1)):
            info = [(i, _compact.I32, value) for i, value in enumerate(
                (1, 0, 1, 0, definition, repetition), 1
            )]
            header = _compact.encode([
                (1, _compact.I32, 3), (2, _compact.I32, 8),
                (3, _compact.I32, 8), (8, _compact.STRUCT, info),
            ])
            chunk = header + pack("<q", 42)
            meta = {4: 0, 5: 1, 6: 8, 7: len(chunk), 9: 4}
            file = io.BytesIO(b"PAR1" + chunk)
            pages = parquet._pages(file, meta, path, 4 + len(chunk), buffer_layout=parquet._buffer_layout(path[0]))
            with patch.object(parquet, "_levels", side_effect=AssertionError):
                if repetition or definition:
                    with self.assertRaisesRegex(ValueError, "Unexpected Parquet levels"):
                        list(pages)
                else:
                    page, = pages
                    self.assertEqual(list(page[2]), [42])
                    self.assertTrue(page[2].readonly)

    def test_numeric_buffer_path_across_unicode_row_groups(self):
        rows = [{"编号": i, "other": -i} for i in range(13)]
        Parquet.save(self.path, rows, schema={"编号": "int64", "other": "int64"}, row_group_size=4)
        for name, backend in backends():
            with self.subTest(backend=name), backend:
                pages = list(Parquet.load_buffers(self.path, "编号"))
                self.assertEqual([len(page) for page in pages], [4, 4, 4, 1])
                self.assertEqual([v for page in pages for v in page], list(range(13)))

    def test_small_numeric_groups_share_reads_only_for_single_column_files(self):
        for projected in (False, True):
            schema = {"id": "int64"}
            if projected:
                schema["other"] = "int64"
            rows = [dict.fromkeys(schema, i) for i in range(64)]
            Parquet.save(self.path, rows, schema=schema, row_group_size=4)
            with patch.object(MappedReader, "readinto", autospec=True, side_effect=MappedReader.readinto) as read:
                pages = list(Parquet.load_buffers(self.path, "id"))
            self.assertEqual([v for page in pages for v in page], list(range(64)))
            if projected:
                read.assert_not_called()
            else:
                self.assertGreater(read.call_count, 0)
                self.assertLess(read.call_count, len(pages))

    def test_medium_numeric_groups_skip_large_read_ahead_buffer(self):
        rows = [{"id": i} for i in range(4096)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=2048)
        with (
            patch.object(io, "DEFAULT_BUFFER_SIZE", 128 << 10),
            patch.object(MappedReader, "readinto", autospec=True, side_effect=MappedReader.readinto) as read,
        ):
            pages = list(Parquet.load_buffers(self.path, "id"))
        self.assertEqual([v for page in pages for v in page], list(range(len(rows))))
        read.assert_not_called()

    def test_many_small_numeric_groups_share_bounded_reads(self):
        rows = [{"id": i} for i in range(8192)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=256)
        with patch.object(MappedReader, "readinto", autospec=True, side_effect=MappedReader.readinto) as read:
            pages = list(Parquet.load_buffers(self.path, "id"))
        self.assertEqual([v for page in pages for v in page], list(range(len(rows))))
        self.assertLessEqual(read.call_count, 2)

    def test_numeric_buffer_layout_reused_across_groups(self):
        Parquet.save(self.path, [{"id": i} for i in range(17)], schema={"id": "int32"}, row_group_size=4)
        with patch.object(parquet, "_number_format", wraps=parquet._number_format) as fmt:
            pages = list(Parquet.load_buffers(self.path, "id"))
        fmt.assert_called_once()
        self.assertEqual([v for page in pages for v in page], list(range(17)))

    def test_small_numeric_pages_require_exact_header_and_budget(self):
        Parquet.save(self.path, [{"id": 42}], schema={"id": "int64"})
        with self.path.open("rb") as file:
            _, _, leaves, groups, footer, _ = parquet._metadata(file, ("id",))
            layout = parquet._buffer_layout(leaves[0][0])
            meta = groups[0][1][0][3]
            with patch.object(parquet, "native") as module:
                page, = parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout)
                module.assert_not_called()
                self.assertEqual(list(page[2]), [42])
            with patch.object(parquet, "sys", byteorder="big"):
                page, = parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout)
                self.assertEqual(page[2], (42,))
            with self.assertRaisesRegex(ValueError, "page extent"):
                list(parquet._pages(file, {**meta, 6: 1}, leaves[0], footer, buffer_layout=layout))
            file.seek(0)
            corrupt = bytearray(file.read())
            corrupt[meta[9] + 1] = 6  # V2 page type without a V2 header
            with self.assertRaisesRegex(ValueError, "page header"):
                list(parquet._pages(io.BytesIO(corrupt), meta, leaves[0], footer, buffer_layout=layout))

    def test_dense_numeric_probe_falls_back_for_multiple_pages(self):
        rows = [{"id": i} for i in range(2)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=1)
        with self.path.open("rb") as file:
            _, _, leaves, groups, footer, _ = parquet._metadata(file, ("id",))
            layout = parquet._buffer_layout(leaves[0][0])
            # Treat two adjacent single-column chunks as one two-page chunk.
            first, second = (group[1][0][3] for group in groups)
            meta = {**first, 5: 2, 6: first[6] + second[6], 7: first[7] + second[7]}
            with (
                patch.object(file, "read", wraps=file.read) as read,
                patch.object(parquet, "_dense_page_prefix", wraps=parquet._dense_page_prefix) as prefix,
            ):
                pages = list(parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout))
            prefix.assert_called_once()
            self.assertEqual([call.args[0] for call in read.call_args_list], [meta[7], second[7]])
            self.assertEqual([list(page[2]) for page in pages], [[0], [1]])

    def test_medium_dense_numeric_page_uses_one_read(self):
        rows = [{"id": i} for i in range(32768)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=len(rows))
        with self.path.open("rb") as file:
            _, _, leaves, groups, footer, _ = parquet._metadata(file, ("id",))
            layout = parquet._buffer_layout(leaves[0][0])
            meta = groups[0][1][0][3]
            with patch.object(file, "read", wraps=file.read) as read:
                page, = parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout)
            read.assert_called_once_with(meta[7])
            self.assertEqual(list(page[2]), list(range(len(rows))))

    def test_large_dense_numeric_page_checks_payload_extent(self):
        rows = [{"id": i} for i in range(32769)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=len(rows))
        with self.path.open("rb") as file:
            _, _, leaves, groups, footer, _ = parquet._metadata(file, ("id",))
            layout = parquet._buffer_layout(leaves[0][0])
            meta = groups[0][1][0][3]
            with patch.object(parquet, "native") as module:
                page, = parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout)
                module.assert_not_called()
                self.assertTrue(page[2].readonly)
                self.assertEqual(list(page[2]), list(range(len(rows))))
            truncated = io.BytesIO(self.path.read_bytes()[:footer - 1])
            with self.assertRaises(_compact.Truncated):
                list(parquet._pages(truncated, meta, leaves[0], footer, buffer_layout=layout))

    def test_small_numeric_pages_reuse_header_read(self):
        rows = [{"id": i} for i in range(10240)]
        Parquet.save(self.path, rows, schema={"id": "int64"}, row_group_size=6144)
        with self.path.open("rb") as file:
            _, _, leaves, groups, footer, _ = parquet._metadata(file, ("id",))
            layout = parquet._buffer_layout(leaves[0][0])
            for group in groups:
                meta = group[1][0][3]
                with patch.object(file, "read", wraps=file.read) as read, \
                        patch.object(file, "seek", wraps=file.seek) as seek, \
                        patch.object(parquet, "_levels", side_effect=AssertionError):
                    page, = parquet._pages(file, meta, leaves[0], footer, buffer_layout=layout)
                self.assertEqual(read.call_count, 1)
                seek.assert_called_once_with(parquet._chunk_start(meta))
                self.assertIsNone(page[0])
                self.assertIsNone(page[1])
                self.assertEqual(len(page[2]), group[3])
        self.assertEqual([v for b in Parquet.load_buffers(self.path, "id") for v in b], list(range(10240)))

    def test_plain_numeric_buffer_widths_and_truncated_views(self):
        for kind, fmt in ((1, "i"), (2, "q"), (4, "f"), (5, "d")):
            node = parquet.Node("value", 0, kind, "")
            data = memoryview(b"header" + pack("<2" + fmt, 7, -3))[6:]
            with self.subTest(fmt=fmt):
                self.assertEqual(list(parquet._plain(data, 2, node, buffers=True)), [7, -3])
                with self.assertRaises(ValueError):
                    parquet._plain(data[:-1], 2, node, buffers=True)

    def test_numeric_buffers_keep_page_bytes_and_reject_late_nulls(self):
        rows = [{"id": i} for i in range(257)]
        for compression in ("none", "gzip"):
            Parquet.save(self.path, rows, schema={"id": "int64"}, compression=compression)
            page, = Parquet.load_buffers(self.path, "id")
            self.assertTrue(page.readonly)
            Parquet.save(self.path, rows[:-1] + [{"id": None}], schema={"id": "int64"},
                         compression=compression)
            self.assertEqual(list(page), list(range(257)))
            with self.assertRaisesRegex(ValueError, "non-null"):
                list(Parquet.load_buffers(self.path, "id"))

    def test_parallel_collection_and_numeric_buffers(self):

        rows = [{"id": i, "words": [str(i), None]} for i in range(33)]
        Parquet.save(self.path, rows, schema={"id": "int32", "words": ["string"]}, row_group_size=8)
        self.assertEqual(Parquet.load(self.path).collect(), rows)
        pages = list(Parquet.load_buffers(self.path, "id"))
        self.assertTrue(all(page.readonly and page.format == "i" for page in pages))
        self.assertEqual([v for page in pages for v in page], list(range(33)))
        Parquet.save(self.path, [{"id": None}], schema={"id": "int32"})
        with self.assertRaisesRegex(ValueError, "non-null"):
            list(Parquet.load_buffers(self.path, "id"))
