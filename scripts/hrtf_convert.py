#!/usr/bin/env python3
# pyright: strict
"""
Convert open-licenced HRTF datasets (SADIE II SOFA or MIT Media Lab KEMAR ``compact.zip``) into
Cavendish's deterministic ``48 000 Hz`` compact binary format (``.cavhrtf``, magic ``CAVH`` v1),
enforcing the repository's licence policy and re-measuring the ``E1``--``E5`` binaural criteria at
``48 kHz`` (``TASK-S31-04``, ``docs/research/audio.md`` sections 2.6 and 8).

    SOFA (.sofa) or KEMAR compact.zip  -->  check_licence  -->  resample_48k  -->  .cavhrtf + audit

Usage:
    python scripts/hrtf_convert.py <input.sofa|compact.zip|dir> --out <out.cavhrtf> [options]
    python scripts/hrtf_convert.py --self-test

Options:
    --licence auto|sadie2|mit-kemar   Dataset licence tag (refuses cipic, hutubs, steam-audio).
    --storage i16|f32                 Tap encoding: i16 (compact, default) or f32.
    --grid full|compact710            Keep all directions or select the 710-point KEMAR sphere.
    --taps <N>                        Output FIR tap count at 48 kHz (default: auto, 128..256).
    --symmetric                       Store right hemisphere (0..180 deg) with mirror flag.
    --audit                           Print E1..E5 48 kHz ITD/ILD/interpolation/ambisonic audit.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import math
import os
import struct
import sys
import wave
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, Sequence, TypeVar, final

import numpy as np
from numpy.typing import NDArray

T = TypeVar("T")
U = TypeVar("U")
E = TypeVar("E")
F = TypeVar("F")

FloatArray = NDArray[np.float64]


# ====================================== RESULT VALUE ======================================

@final
@dataclass(frozen = True)
class Ok(Generic[T]):
    """
    Successful outcome carrying ``value``.

    Attributes:
        value (T): The computed value.
    """

    value: T

    def is_ok(self) -> bool:
        """Whether this outcome is ``Ok``."""
        return True

    def map(self, fn: Callable[[T], U]) -> Result[U, E]:
        """Transforms ``value`` with ``fn``."""
        return Ok(fn(self.value))

    def map_err(self, fn: Callable[[E], F]) -> Result[T, F]:
        """Leaves ``Ok`` unchanged."""
        del fn
        return Ok(self.value)


@final
@dataclass(frozen = True)
class Err(Generic[E]):
    """
    Refusal or failure outcome carrying structured ``error``.

    Attributes:
        error (E): Typed error value explaining the refusal.
    """

    error: E

    def is_ok(self) -> bool:
        """Whether this outcome is ``Ok``."""
        return False

    def map(self, fn: Callable[[T], U]) -> Result[U, E]:
        """Leaves ``Err`` unchanged."""
        del fn
        return Err(self.error)

    def map_err(self, fn: Callable[[E], F]) -> Result[T, F]:
        """Transforms ``error`` with ``fn``."""
        return Err(fn(self.error))


Result = Ok[T] | Err[E]


# ===================================== ERROR CATALOG ======================================

class ConvertError:
    """Base family for HRTF conversion and validation refusals."""

    code: str


@final
@dataclass(frozen = True)
class FlaggedLicence(ConvertError):
    """
    Dataset carries a flagged, non-open, or unverified licence and cannot be converted.

    Attributes:
        tag    (str): Detected or requested dataset tag (``cipic``, ``hutubs``, ``steam-audio``).
        reason (str): Human-readable explanation of why the dataset is refused.
        code   (str): Stable error code ``hrtf.flagged_licence``.
    """

    tag:    str
    reason: str
    code:   str = "hrtf.flagged_licence"


@final
@dataclass(frozen = True)
class InvalidDataset(ConvertError):
    """
    Input file or arguments violate structural, physical, or numerical bounds.

    Attributes:
        field  (str): Parameter or dataset field that failed validation.
        reason (str): Explanation of the structural or numerical fault.
        code   (str): Stable error code ``hrtf.invalid_dataset``.
    """

    field:  str
    reason: str
    code:   str = "hrtf.invalid_dataset"


@final
@dataclass(frozen = True)
class IoFailure(ConvertError):
    """
    Input or output path could not be read or written.

    Attributes:
        path   (str): Filesystem path involved.
        reason (str): Operating-system or archive failure text.
        code   (str): Stable error code ``hrtf.io``.
    """

    path:   str
    reason: str
    code:   str = "hrtf.io"


# ==================================== FORMAT CONSTANTS ====================================

TARGET_FS_HZ:          int   = 48_000
KEMAR_SOURCE_FS_HZ:    float = 44_100.0
SOUND_SPEED_M_S:       float = 343.2
CAVHRTF_MAGIC:         bytes = b"CAVH"
CAVHRTF_VERSION:       int   = 1

LICENCE_SADIE2:        int   = 1
LICENCE_MIT_KEMAR:     int   = 2
LICENCE_SYNTHETIC:     int   = 3
LICENCE_FLAGGED_CIPIC: int   = 0x80
LICENCE_FLAGGED_HUTUB: int   = 0x81
LICENCE_FLAGGED_STEAM: int   = 0x82
LICENCE_UNVERIFIED:    int   = 0xFF

STORAGE_I16:           int   = 1
STORAGE_F32:           int   = 2
FLAG_SYMMETRIC_MIRROR: int   = 0x0001

MAX_DIRECTIONS:        int   = 16_384
MAX_ENCODED_DIRS:      int   = 4_096
MAX_TAPS:              int   = 256
MIN_TAPS:              int   = 16
MAX_ABS_TAP:           float = 1_000.0

KEMAR_ELEVATIONS_DEG: tuple[tuple[int, int], ...] = (
    (-40, 29), (-30, 30), (-20, 36), (-10, 36), (0, 36), (10, 36), (20, 36),
    (30, 30), (40, 29), (50, 23), (60, 18), (70, 12), (80, 6), (90, 1),
)
"""Standard 710-direction MIT KEMAR spherical grid: ``(elevation_deg, half_count_180)``."""


@dataclass(frozen = True)
class RawHrtfDataset:
    """
    Unresampled HRTF dataset in Cavendish's clockwise-right spherical convention.

    Azimuth is in ``[0, 360)`` degrees with ``0`` straight ahead (``+Y``) and ``+90`` toward the
    listener's **right ear** (``+X``); elevation is in ``[-90, +90]`` degrees (``+90`` up, ``+Z``).
    ``ir`` has shape ``[M, 2, N]`` where channel ``0`` is left ear and channel ``1`` is right ear.

    Attributes:
        azimuth_deg   (FloatArray): ``[M]`` clockwise-right azimuths, degrees.
        elevation_deg (FloatArray): ``[M]`` elevations, degrees.
        ir            (FloatArray): ``[M, 2, N]`` ``[left, right]`` impulse responses.
        sample_rate   (float):      Source sample rate, hertz.
        licence_code  (int):        Validated ``LICENCE_*`` code.
        title         (str):        Short dataset title and citation metadata.
        symmetric_src (bool):       True when input came from a symmetric half-sphere archive.
    """

    azimuth_deg:   FloatArray
    elevation_deg: FloatArray
    ir:            FloatArray
    sample_rate:   float
    licence_code:  int
    title:         str
    symmetric_src: bool


@dataclass(frozen = True)
class AuditMetrics:
    """
    Measured ``E1``--``E5`` binaural validation numbers at ``48 000 Hz``.

    Attributes:
        directions           (int):   Full-sphere direction count after mirroring.
        taps                 (int):   FIR tap length at 48 kHz.
        woodworth_radius_cm  (float): Fitted effective Woodworth head radius ``a``, centimetres.
        woodworth_rms_us     (float): Horizontal ITD residual vs Woodworth fit, microseconds RMS.
        itd_az90_us          (float): Measured horizontal ITD at ``az = +90 deg``, microseconds.
        ild_4k_az90_db       (float): Measured ``4 kHz`` octave-band ILD at ``+90 deg``, dB.
        ild_500_az90_db      (float): Measured ``500 Hz`` octave-band ILD at ``+90 deg``, dB.
        e3_max_itd_diff_us   (float): Worst rendered-noise vs HRIR ITD error over 30, 60, 90 deg.
        e3_max_ild_diff_db   (float): Worst rendered-noise vs HRIR 4 kHz ILD error (dB).
        e4_naive_comb_60_db  (float): Naive sample-wise blend 4 kHz change at ``Delta = 60 deg``.
        e4_naive_itd_120_us  (float): Naive sample-wise blend ITD error at ``Delta = 120 deg``.
        e4_align_comb_60_db  (float): Time-aligned blend 4 kHz change at ``Delta = 60 deg``.
        e4_align_itd_120_us  (float): Time-aligned blend ITD error vs bracket mean at 120 deg.
        e5_order1_itd_rms_us (float): Held-out spherical-harmonic order-1 ITD RMS error, us.
        e5_order2_itd_rms_us (float): Held-out spherical-harmonic order-2 ITD RMS error, us.
        e5_order3_itd_rms_us (float): Held-out spherical-harmonic order-3 ITD RMS error, us.
        resample_itd_rms_us  (float): 48 kHz vs source horizontal ITD RMS difference, us.
        resample_ild_rms_db  (float): 48 kHz vs source 25-point horizontal ILD RMS diff, dB.
    """

    directions:           int
    taps:                 int
    woodworth_radius_cm:  float
    woodworth_rms_us:     float
    itd_az90_us:          float
    ild_4k_az90_db:       float
    ild_500_az90_db:      float
    e3_max_itd_diff_us:   float
    e3_max_ild_diff_db:   float
    e4_naive_comb_60_db:  float
    e4_naive_itd_120_us:  float
    e4_align_comb_60_db:  float
    e4_align_itd_120_us:  float
    e5_order1_itd_rms_us: float
    e5_order2_itd_rms_us: float
    e5_order3_itd_rms_us: float
    resample_itd_rms_us:  float
    resample_ild_rms_db:  float


# =================================== LICENCE VALIDATION ===================================

def classify_licence(
    requested: str,
    hint_text: str,
) -> Result[tuple[int, str], ConvertError]:
    """
    Validates requested and metadata-inferred licence provenance against Cavendish's open-data
    policy (``docs/research/audio.md`` section 8).

    Refuses ``CIPIC``, ``HUTUBS``, ``Steam Audio`` default HRTF, and any unverified dataset.

    Args:
        requested (str): ``--licence`` flag (``auto``, ``sadie2``, ``mit-kemar``, etc.).
        hint_text (str): Concatenated filename and SOFA header metadata strings.
    Returns:
        Result[tuple[int, str], ConvertError]: ``(licence_code, citation_summary)`` or refusal.
    """
    req_low  = requested.strip().lower()
    hint_low = hint_text.lower()

    if req_low in ("cipic",) or "cipic" in hint_low or "ucdavis" in hint_low:
        return Err(FlaggedLicence(
            tag    = "CIPIC",
            reason = "CIPIC HRTF terms are non-open/unverified (UC Davis 410 Gone); refused",
        ))
    if req_low in ("hutubs",) or "hutubs" in hint_low:
        return Err(FlaggedLicence(
            tag    = "HUTUBS",
            reason = "HUTUBS dataset licence is unverified on the SOFA index; refused",
        ))
    if req_low in ("steam-audio", "steamaudio", "phonon") \
            or "steam audio" in hint_low or "steamaudio" in hint_low:
        return Err(FlaggedLicence(
            tag    = "SteamAudio",
            reason = "Steam Audio default HRTF source and licence are unstated; refused",
        ))
    if req_low not in ("auto", "sadie2", "mit-kemar", "synthetic"):
        return Err(FlaggedLicence(
            tag    = requested,
            reason = f"unrecognised or unverified HRTF licence `{requested}`; "
                     "allowed: sadie2 (Apache-2.0) or mit-kemar (citation)",
        ))

    if req_low == "sadie2" or (req_low == "auto" and "sadie" in hint_low and "apache" in hint_low):
        if "sadie" in hint_low and "apache" not in hint_low and req_low == "auto":
            return Err(FlaggedLicence(
                tag    = "SADIE-unverified",
                reason = "SADIE metadata lacked Apache-2.0 License attribute",
            ))
        return Ok((
            LICENCE_SADIE2,
            "SADIE II Database (Copyright 2018 University of York, Apache-2.0; "
            "cite Armstrong, Thresh, Murphy & Kearney 2018, Appl. Sci. 8(11) 2029)",
        ))

    if req_low == "mit-kemar" or (req_low == "auto" and "kemar" in hint_low and "mit" in hint_low):
        return Ok((
            LICENCE_MIT_KEMAR,
            "MIT Media Lab KEMAR (Copyright 1994 MIT Media Lab, provided without usage "
            "restrictions; cite Gardner & Martin 1995, JASA 97(6) 3907)",
        ))

    if req_low == "synthetic":
        return Ok((
            LICENCE_SYNTHETIC,
            "Cavendish synthetic spherical-head + pinna test dataset (internal)",
        ))

    return Err(FlaggedLicence(
        tag    = "Unverified",
        reason = "could not prove open licence from metadata; pass --licence sadie2 or mit-kemar "
                 "only after verifying LICENSE.txt / hrtfdoc.txt",
    ))


# ================================ PURE-PYTHON SOFA READER =================================

class _Hdf5SofaReader:
    """
    Minimal pure-Python HDF5 Superblock v2 / B-tree v1 reader for ``SimpleFreeFieldHRIR`` SOFA
    files when neither ``h5py`` nor ``netCDF4`` is installed.
    """

    def __init__(self, raw: bytes) -> None:
        self.__raw: bytes = raw

    def read_sofa(self) -> Result[tuple[FloatArray, FloatArray, float, str], ConvertError]:
        """
        Extracts ``(source_pos, data_ir, sample_rate_hz, metadata_text)`` from ``self.__raw``.

        Returns:
            Result[tuple[FloatArray, FloatArray, float, str], ConvertError]: Parsed arrays.
        """
        buf = self.__raw
        if len(buf) < 48 or buf[:8] != b"\x89HDF\r\n\x1a\n":
            return Err(InvalidDataset("sofa", "file does not start with HDF5 signature"))
        ver = buf[8]
        if ver not in (2, 3):
            return Err(InvalidDataset(
                "sofa",
                f"HDF5 superblock v{ver} needs h5py or netCDF4 installed",
            ))
        sz_off, sz_len = buf[9], buf[10]
        if sz_off != 8 or sz_len != 8:
            return Err(InvalidDataset("sofa", "expected 64-bit HDF5 offsets and lengths"))
        root_off = int(struct.unpack_from("<Q", buf, 36)[0])

        meta_ascii = "".join(
            chr(b) if 32 <= b < 127 or b == 10 else " "
            for b in buf[:min(len(buf), 131_072)]
        )
        links = self.__find_dataset_offsets(root_off)
        for req in ("SourcePosition", "Data.IR", "Data.SamplingRate"):
            if req not in links:
                return Err(InvalidDataset("sofa", f"missing required SOFA variable `{req}`"))

        sp_res = self.__read_dataset(links["SourcePosition"])
        if not isinstance(sp_res, Ok):
            return Err(sp_res.error)
        ir_res = self.__read_dataset(links["Data.IR"])
        if not isinstance(ir_res, Ok):
            return Err(ir_res.error)
        sr_res = self.__read_dataset(links["Data.SamplingRate"])
        if not isinstance(sr_res, Ok):
            return Err(sr_res.error)

        sp_arr, sp_attrs = sp_res.value
        ir_arr, _        = ir_res.value
        sr_arr, _        = sr_res.value
        fs_hz            = float(sr_arr.reshape(-1)[0])

        coord_type = sp_attrs.get("Type", "spherical").lower()
        if "cartesian" in coord_type:
            sp_arr = _cartesian_to_sofa_spherical(sp_arr)
        return Ok((sp_arr, ir_arr, fs_hz, meta_ascii))

    def __read_ohdr_messages(self, offset: int) -> list[tuple[int, int, bytes]]:
        """Collects ``(msg_type, msg_flags, payload)`` across an ``OHDR`` and any ``OCHK``s."""
        buf = self.__raw
        if buf[offset:offset + 4] != b"OHDR":
            return []
        flags = buf[offset + 5]
        pos   = offset + 6
        if flags & 0x20:
            pos += 16
        if flags & 0x10:
            pos += 4
        size_len    = 1 << (flags & 0x03)
        chunk0_size = int.from_bytes(buf[pos:pos + size_len], "little")
        pos        += size_len
        has_order   = bool(flags & 0x04)

        spans: list[tuple[int, int]] = [(pos, pos + chunk0_size)]
        out:   list[tuple[int, int, bytes]] = []
        while spans:
            cur, end = spans.pop(0)
            while cur + 4 <= end:
                mtype  = buf[cur]
                msize  = int(struct.unpack_from("<H", buf, cur + 1)[0])
                mflags = buf[cur + 3]
                cur   += 6 if has_order else 4
                mdata  = buf[cur:cur + msize]
                cur   += msize
                if mtype == 0x10 and len(mdata) >= 16:
                    cont_off, cont_len = struct.unpack_from("<QQ", mdata, 0)
                    if buf[cont_off:cont_off + 4] == b"OCHK":
                        spans.append((cont_off + 4, cont_off + cont_len - 4))
                else:
                    out.append((mtype, mflags, mdata))
        return out

    def __find_dataset_offsets(self, root_off: int) -> dict[str, int]:
        """Finds named root dataset object-header offsets from Link messages or fractal heap."""
        found: dict[str, int] = {}
        for mtype, _, mdata in self.__read_ohdr_messages(root_off):
            if mtype == 0x06:
                parsed = self.__parse_link_message(mdata)
                if parsed is not None:
                    found[parsed[0]] = parsed[1]
        if len(found) >= 3:
            return found

        buf = self.__raw
        for target in ("SourcePosition", "Data.IR", "Data.SamplingRate"):
            needle = target.encode("ascii")
            search = 0
            while True:
                idx = buf.find(needle, search)
                if idx < 0:
                    break
                search = idx + 1
                if idx >= 1 and buf[idx - 1] == len(needle):
                    after = idx + len(needle)
                    if after + 8 <= len(buf):
                        cand = int(struct.unpack_from("<Q", buf, after)[0])
                        if 0 < cand + 6 < len(buf) and buf[cand:cand + 4] == b"OHDR":
                            found[target] = cand
                            break
        return found

    def __parse_link_message(self, mdata: bytes) -> tuple[str, int] | None:
        """Decodes an HDF5 v1 Link message (type ``0x06``) targeting a hard link."""
        if len(mdata) < 4 or mdata[0] != 1:
            return None
        lflags = mdata[1]
        pos    = 2
        if lflags & 0x08:
            if mdata[pos] != 0:
                return None
            pos += 1
        if lflags & 0x04:
            pos += 8
        if lflags & 0x10:
            pos += 1
        len_size = 1 << (lflags & 0x03)
        if pos + len_size > len(mdata):
            return None
        name_len = int.from_bytes(mdata[pos:pos + len_size], "little")
        pos     += len_size
        if pos + name_len + 8 > len(mdata):
            return None
        name = mdata[pos:pos + name_len].decode("utf-8", errors = "replace")
        addr = int(struct.unpack_from("<Q", mdata, pos + name_len)[0])
        return (name, addr)

    def __read_dataset(
        self,
        ohdr_off: int,
    ) -> Result[tuple[FloatArray, dict[str, str]], ConvertError]:
        """Reads an ``f32`` or ``f64`` dataset (compact, contiguous, or B-tree v1 chunked)."""
        msgs  = self.__read_ohdr_messages(ohdr_off)
        shape: tuple[int, ...] = ()
        dtype = np.dtype("<f8")
        layout_msg: bytes | None = None
        deflate = False
        shuffle_bytes = 0
        attrs: dict[str, str] = {}

        for mtype, _, mdata in msgs:
            if mtype == 0x01:
                ver  = mdata[0]
                rank = mdata[1]
                pos  = 4 if ver == 2 else 8
                dims = [int(struct.unpack_from("<Q", mdata, pos + 8 * i)[0]) for i in range(rank)]
                shape = tuple(dims)
            elif mtype == 0x03 and len(mdata) >= 8:
                cls_ver = mdata[0] & 0x0F
                size_b  = int(struct.unpack_from("<I", mdata, 4)[0])
                big_end = bool(mdata[1] & 0x01)
                endian  = ">" if big_end else "<"
                if cls_ver == 1 and size_b in (4, 8):
                    dtype = np.dtype(f"{endian}f{size_b}")
            elif mtype == 0x08:
                layout_msg = mdata
            elif mtype == 0x0B:
                fver = mdata[0]
                nf   = mdata[1]
                pos  = 2 if fver == 2 else 8
                for _ in range(nf):
                    if pos + 6 > len(mdata):
                        break
                    fid = int(struct.unpack_from("<H", mdata, pos)[0])
                    if fver == 1 or fid >= 256:
                        nlen = int(struct.unpack_from("<H", mdata, pos + 2)[0])
                        flg_off = pos + 4
                        ncd  = int(struct.unpack_from("<H", mdata, pos + 6)[0])
                        pos += 8 + ((nlen + 7) & ~7)
                    else:
                        flg_off = pos + 2
                        ncd  = int(struct.unpack_from("<H", mdata, pos + 4)[0])
                        pos += 6
                    del flg_off
                    cd_vals = [
                        int(struct.unpack_from("<I", mdata, pos + 4 * k)[0])
                        for k in range(ncd)
                    ]
                    pos += 4 * ncd
                    if fver == 1 and (ncd & 1):
                        pos += 4
                    if fid == 1:
                        deflate = True
                    elif fid == 2 and cd_vals:
                        shuffle_bytes = cd_vals[0]
            elif mtype == 0x0C:
                parsed_attr = self.__parse_string_attr(mdata)
                if parsed_attr is not None:
                    attrs[parsed_attr[0]] = parsed_attr[1]

        if layout_msg is None:
            return Err(InvalidDataset("sofa", "dataset lacks HDF5 Data Layout message"))

        lver   = layout_msg[0]
        lclass = layout_msg[1]
        buf    = self.__raw
        total_elems = int(math.prod(shape)) if shape else 1

        if lver in (3, 4) and lclass == 0:
            csz = int(struct.unpack_from("<H", layout_msg, 2)[0])
            arr = np.frombuffer(layout_msg[4:4 + csz], dtype = dtype).astype(np.float64)
            return Ok((arr.reshape(shape) if shape else arr, attrs))

        if lver == 3 and lclass == 1:
            addr, size_bytes = struct.unpack_from("<QQ", layout_msg, 2)
            if addr == 0xFFFF_FFFF_FFFF_FFFF:
                return Ok((np.zeros(shape or (1,), dtype = np.float64), attrs))
            raw_slice = buf[addr:addr + min(size_bytes, total_elems * dtype.itemsize)]
            arr = np.frombuffer(raw_slice, dtype = dtype).astype(np.float64)
            return Ok((arr.reshape(shape) if shape else arr, attrs))

        if lver == 3 and lclass == 2:
            ndims      = layout_msg[2]
            btree_addr = int(struct.unpack_from("<Q", layout_msg, 3)[0])
            cdims      = [
                int(struct.unpack_from("<I", layout_msg, 11 + 4 * i)[0])
                for i in range(ndims)
            ]
            chunk_shape = tuple(cdims[:-1])
            out = np.zeros(shape, dtype = dtype)
            self.__collect_btree_chunks(
                btree_addr, len(shape), chunk_shape, dtype, deflate, shuffle_bytes, out,
            )
            return Ok((out.astype(np.float64), attrs))

        return Err(InvalidDataset(
            "sofa",
            f"unsupported HDF5 layout v{lver} class {lclass}; install h5py to read this SOFA",
        ))

    def __collect_btree_chunks(
        self,
        node_addr:     int,
        rank:          int,
        chunk_shape:   tuple[int, ...],
        dtype:         np.dtype[np.floating],
        deflate:       bool,
        shuffle_bytes: int,
        out:           NDArray[np.floating],
    ) -> None:
        """Traverses an HDF5 v1 chunk B-tree (``TREE``, type 1) into ``out``."""
        buf = self.__raw
        if buf[node_addr:node_addr + 4] != b"TREE" or buf[node_addr + 4] != 1:
            return
        level   = buf[node_addr + 5]
        entries = int(struct.unpack_from("<H", node_addr + 6, buf)[0]) \
            if False else int(struct.unpack_from("<H", buf, node_addr + 6)[0])
        pos     = node_addr + 24
        key_len = 8 + 8 * (rank + 1)
        chunk_nbytes = int(math.prod(chunk_shape)) * dtype.itemsize

        for _ in range(entries):
            csize = int(struct.unpack_from("<I", buf, pos)[0])
            fmask = int(struct.unpack_from("<I", buf, pos + 4)[0])
            coords = [
                int(struct.unpack_from("<Q", buf, pos + 8 + 8 * d)[0])
                for d in range(rank)
            ]
            child_addr = int(struct.unpack_from("<Q", buf, pos + key_len)[0])
            pos += key_len + 8
            if level > 0:
                self.__collect_btree_chunks(
                    child_addr, rank, chunk_shape, dtype, deflate, shuffle_bytes, out,
                )
                continue
            raw_chunk = buf[child_addr:child_addr + csize]
            if deflate and not (fmask & 0x01):
                raw_chunk = zlib.decompress(raw_chunk)
            if shuffle_bytes > 1 and not (fmask & 0x02):
                arr_u8    = np.frombuffer(raw_chunk, dtype = np.uint8)
                n_elem    = len(arr_u8) // shuffle_bytes
                raw_chunk = arr_u8.reshape(shuffle_bytes, n_elem).T.tobytes()
            chunk_arr = np.frombuffer(raw_chunk[:chunk_nbytes], dtype = dtype).reshape(chunk_shape)
            slices = tuple(
                slice(coords[d], min(out.shape[d], coords[d] + chunk_shape[d]))
                for d in range(rank)
            )
            sub_slices = tuple(slice(0, s.stop - s.start) for s in slices)
            out[slices] = chunk_arr[sub_slices]

    def __parse_string_attr(self, mdata: bytes) -> tuple[str, str] | None:
        """Extracts ``(attr_name, string_value)`` from an HDF5 Attribute message when string."""
        if len(mdata) < 9:
            return None
        ver = mdata[0]
        if ver == 3:
            nsz = int(struct.unpack_from("<H", mdata, 2)[0])
            tsz = int(struct.unpack_from("<H", mdata, 4)[0])
            ssz = int(struct.unpack_from("<H", mdata, 6)[0])
            pos = 9
        elif ver in (1, 2):
            nsz = int(struct.unpack_from("<H", mdata, 2)[0])
            tsz = int(struct.unpack_from("<H", mdata, 4)[0])
            ssz = int(struct.unpack_from("<H", mdata, 6)[0])
            pos = 8
        else:
            return None
        name = mdata[pos:pos + nsz].rstrip(b"\x00").decode("utf-8", errors = "replace")
        if ver == 1:
            pos += (nsz + 7) & ~7
            dt_msg = mdata[pos:pos + tsz]
            pos += (tsz + 7) & ~7
            pos += (ssz + 7) & ~7
        else:
            pos += nsz
            dt_msg = mdata[pos:pos + tsz]
            pos += tsz + ssz
        if not dt_msg or (dt_msg[0] & 0x0F) not in (3, 9):
            return None
        tail = mdata[pos:]
        printable = "".join(chr(b) for b in tail if 32 <= b < 127)
        return (name, printable.strip()) if printable.strip() else None


def _cartesian_to_sofa_spherical(xyz: FloatArray) -> FloatArray:
    """Converts SOFA Cartesian ``(x_front, y_left, z_up)`` into ``(az_ccw_deg, el_deg, r)``."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    r       = np.sqrt(x * x + y * y + z * z)
    r_safe  = np.where(r > 1e-12, r, 1.0)
    el_deg  = np.degrees(np.arcsin(np.clip(z / r_safe, -1.0, 1.0)))
    az_deg  = np.degrees(np.arctan2(y, x)) % 360.0
    return np.stack([az_deg, el_deg, r], axis = 1)


def load_sofa_file(
    path:      Path,
    requested: str = "auto",
) -> Result[RawHrtfDataset, ConvertError]:
    """
    Loads a ``SimpleFreeFieldHRIR`` ``.sofa`` file via ``h5py`` / ``netCDF4`` if installed or via
    the built-in pure-Python HDF5 v2 reader, validating its open licence.

    Args:
        path      (Path): Path to the ``.sofa`` file.
        requested (str):  Requested ``--licence`` tag.
    Returns:
        Result[RawHrtfDataset, ConvertError]: Loaded dataset in Cavendish clockwise-right coords.
    """
    if not path.is_file():
        return Err(IoFailure(str(path), "SOFA file does not exist"))

    sp_arr: FloatArray | None = None
    ir_arr: FloatArray | None = None
    fs_hz:  float             = 0.0
    meta_parts: list[str]     = [path.name]

    for mod_name in ("h5py", "netCDF4"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod_name == "h5py":
            with mod.File(path, "r") as handle:
                for k, v in handle.attrs.items():
                    meta_parts.append(f"{k}={v}")
                sp_ds  = handle["SourcePosition"]
                sp_arr = np.asarray(sp_ds[...], dtype = np.float64)
                ctype  = str(sp_ds.attrs.get("Type", "spherical")).lower()
                if "cartesian" in ctype:
                    sp_arr = _cartesian_to_sofa_spherical(sp_arr)
                ir_arr = np.asarray(handle["Data.IR"][...], dtype = np.float64)
                fs_hz  = float(np.asarray(handle["Data.SamplingRate"][...]).reshape(-1)[0])
            break
        with mod.Dataset(path, "r") as ds:
            for k in ds.ncattrs():
                meta_parts.append(f"{k}={getattr(ds, k)}")
            sp_var = ds.variables["SourcePosition"]
            sp_arr = np.asarray(sp_var[:], dtype = np.float64)
            ctype  = str(getattr(sp_var, "Type", "spherical")).lower()
            if "cartesian" in ctype:
                sp_arr = _cartesian_to_sofa_spherical(sp_arr)
            ir_arr = np.asarray(ds.variables["Data.IR"][:], dtype = np.float64)
            fs_hz  = float(np.asarray(ds.variables["Data.SamplingRate"][:]).reshape(-1)[0])
        break

    if sp_arr is None or ir_arr is None:
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            return Err(IoFailure(str(path), str(exc)))
        parsed = _Hdf5SofaReader(raw_bytes).read_sofa()
        if not isinstance(parsed, Ok):
            return Err(parsed.error)
        sp_arr, ir_arr, fs_hz, ascii_meta = parsed.value
        meta_parts.append(ascii_meta)

    lic_res = classify_licence(requested, "\n".join(meta_parts))
    if not isinstance(lic_res, Ok):
        return Err(lic_res.error)
    lic_code, citation = lic_res.value

    if ir_arr.ndim != 3 or ir_arr.shape[1] != 2 or sp_arr.shape[0] != ir_arr.shape[0]:
        return Err(InvalidDataset(
            "Data.IR",
            f"expected shape (M, 2, N) matching SourcePosition, got {ir_arr.shape}",
        ))
    if not (8_000.0 <= fs_hz <= 384_000.0):
        return Err(InvalidDataset("Data.SamplingRate", f"invalid sample rate {fs_hz} Hz"))

    az_right = (-sp_arr[:, 0]) % 360.0
    az_right = np.where(np.abs(az_right - 360.0) < 1e-7, 0.0, az_right)
    el_deg   = np.clip(sp_arr[:, 1], -90.0, 90.0)

    return Ok(RawHrtfDataset(
        azimuth_deg   = az_right,
        elevation_deg = el_deg,
        ir            = ir_arr,
        sample_rate   = fs_hz,
        licence_code  = lic_code,
        title         = f"{path.stem} | {citation}",
        symmetric_src = False,
    ))


# ================================ MIT KEMAR COMPACT LOADER ================================

def load_kemar_compact(
    path:      Path,
    requested: str = "auto",
) -> Result[RawHrtfDataset, ConvertError]:
    """
    Loads the MIT Media Lab KEMAR compact dataset from ``compact.zip`` or its extracted directory
    of ``elev*/H*e*a.wav`` files (``44 100 Hz``, ``128`` taps, ``368`` right-hemisphere files).

    Args:
        path      (Path): ``compact.zip`` archive or extracted directory containing ``elev*``.
        requested (str):  ``--licence`` override (``auto`` or ``mit-kemar``).
    Returns:
        Result[RawHrtfDataset, ConvertError]: 368 right-hemisphere pairs flagged ``symmetric_src``.
    """
    hint = f"{path.name} MIT Media Lab KEMAR compact Gardner Martin 1994"
    if requested.strip().lower() not in ("auto", "mit-kemar"):
        lic_res = classify_licence(requested, path.name)
    else:
        lic_res = classify_licence("mit-kemar" if requested == "auto" else requested, hint)
    if not isinstance(lic_res, Ok):
        return Err(lic_res.error)
    lic_code, citation = lic_res.value

    entries: dict[tuple[int, int], FloatArray] = {}
    fs_found = KEMAR_SOURCE_FS_HZ

    if path.is_file() and path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for member in sorted(zf.namelist()):
                    norm = member.replace("\\", "/")
                    parts = [p for p in norm.split("/") if p]
                    if len(parts) < 2 or not norm.lower().endswith(".wav"):
                        continue
                    elev_part, fname = parts[-2], parts[-1]
                    if not elev_part.startswith("elev"):
                        continue
                    el = int(elev_part[4:])
                    az = int(fname.split("e")[-1][:3])
                    with wave.open(io.BytesIO(zf.read(member)), "rb") as wf:
                        fs_found = float(wf.getframerate())
                        frames   = wf.getnframes()
                        pcm = np.frombuffer(wf.readframes(frames), dtype = "<i2").astype(np.float64)
                        stereo = (pcm.reshape(-1, 2) / 32_768.0).T.copy()
                    entries[(el, az)] = stereo
        except (OSError, zipfile.BadZipFile, wave.Error, ValueError) as exc:
            return Err(IoFailure(str(path), str(exc)))
    elif path.is_dir():
        try:
            for ed in sorted(os.listdir(path)):
                ed_path = path / ed
                if not ed.startswith("elev") or not ed_path.is_dir():
                    continue
                el = int(ed[4:])
                for fn in sorted(os.listdir(ed_path)):
                    if not fn.lower().endswith(".wav"):
                        continue
                    az = int(fn.split("e")[-1][:3])
                    with wave.open(str(ed_path / fn), "rb") as wf:
                        fs_found = float(wf.getframerate())
                        frames   = wf.getnframes()
                        pcm = np.frombuffer(wf.readframes(frames), dtype = "<i2").astype(np.float64)
                        stereo = (pcm.reshape(-1, 2) / 32_768.0).T.copy()
                    entries[(el, az)] = stereo
        except (OSError, wave.Error, ValueError) as exc:
            return Err(IoFailure(str(path), str(exc)))
    else:
        return Err(IoFailure(str(path), "expected .sofa, compact.zip, or KEMAR directory"))

    if not entries:
        return Err(InvalidDataset("kemar", f"no elev*/H*e*a.wav entries found in {path}"))

    keys   = sorted(entries.keys())
    el_arr = np.array([k[0] for k in keys], dtype = np.float64)
    az_arr = np.array([k[1] for k in keys], dtype = np.float64)
    ir_arr = np.stack([entries[k] for k in keys], axis = 0)

    return Ok(RawHrtfDataset(
        azimuth_deg   = az_arr,
        elevation_deg = el_arr,
        ir            = ir_arr,
        sample_rate   = fs_found,
        licence_code  = lic_code,
        title         = citation,
        symmetric_src = True,
    ))


def expand_symmetric_hemisphere(ds: RawHrtfDataset) -> RawHrtfDataset:
    """
    Expands a right-hemisphere symmetric dataset (``0 <= az <= 180``) to the full sphere by
    mirroring ``0 < az < 180`` to ``360 - az`` with left and right ears swapped.

    Args:
        ds (RawHrtfDataset): Dataset to expand (no-op if ``not ds.symmetric_src``).
    Returns:
        RawHrtfDataset: Full-sphere dataset with ``symmetric_src = False``.
    """
    if not ds.symmetric_src:
        return ds
    az_list: list[float]      = []
    el_list: list[float]      = []
    ir_list: list[FloatArray] = []
    for i in range(ds.ir.shape[0]):
        az = float(ds.azimuth_deg[i])
        el = float(ds.elevation_deg[i])
        h  = ds.ir[i]
        az_list.append(az)
        el_list.append(el)
        ir_list.append(h)
        if 0.0 < az < 180.0:
            az_list.append(360.0 - az)
            el_list.append(el)
            ir_list.append(h[::-1].copy())
    order = sorted(range(len(az_list)), key = lambda k: (el_list[k], az_list[k]))
    return RawHrtfDataset(
        azimuth_deg   = np.array([az_list[k] for k in order], dtype = np.float64),
        elevation_deg = np.array([el_list[k] for k in order], dtype = np.float64),
        ir            = np.stack([ir_list[k] for k in order], axis = 0),
        sample_rate   = ds.sample_rate,
        licence_code  = ds.licence_code,
        title         = ds.title,
        symmetric_src = False,
    )


# ============================== RESAMPLING & GRID SELECTION ===============================

def resample_ir_kaiser_sinc(
    ir:          FloatArray,
    fs_in:       float,
    fs_out:      float      = float(TARGET_FS_HZ),
    target_taps: int | None = None,
    half_lobes:  int        = 48,
    kaiser_beta: float      = 10.0,
) -> FloatArray:
    """
    Resamples ``ir`` (shape ``[M, 2, N_in]``) from ``fs_in`` to ``fs_out`` using an exact
    band-limited Kaiser-windowed sinc kernel (``beta = 10``, ``> 100 dB`` stopband rejection),
    preserving sub-sample interaural arrival phase and octave-band ILD.

    Args:
        ir          (FloatArray): Input HRIR array ``[M, 2, N_in]``.
        fs_in       (float):      Source sample rate, hertz.
        fs_out      (float):      Target sample rate, hertz (``48 000.0``).
        target_taps (int | None): Desired output tap count (defaults to ``ceil(N_in * ratio)``).
        half_lobes  (int):        Kernel half-width in source samples.
        kaiser_beta (float):      Kaiser shape parameter ``beta``.
    Returns:
        FloatArray: Resampled HRIR array ``[M, 2, N_out]``.
    """
    n_in  = int(ir.shape[2])
    ratio = fs_out / fs_in
    n_out = target_taps if target_taps is not None else int(math.ceil(float(n_in) * ratio))
    if abs(fs_in - fs_out) < 1e-6:
        return window_taps(ir, n_out)

    t_in   = np.arange(n_in, dtype = np.float64)
    t_out  = np.arange(n_out, dtype = np.float64) / ratio
    diff   = t_out[:, None] - t_in[None, :]
    cutoff = 0.98 * min(1.0, ratio)
    mask   = np.abs(diff) <= float(half_lobes)
    norm_u = np.where(mask, diff / float(half_lobes), 0.0)
    win    = np.where(
        mask,
        np.i0(kaiser_beta * np.sqrt(np.maximum(0.0, 1.0 - norm_u * norm_u))) / np.i0(kaiser_beta),
        0.0,
    )
    kernel = cutoff * np.sinc(cutoff * diff) * win
    flat   = ir.reshape(-1, n_in)
    out    = (flat @ kernel.T).reshape(ir.shape[0], 2, n_out)
    return out


def resample_ir_zoh(
    ir:          FloatArray,
    fs_in:       float,
    fs_out:      float      = float(TARGET_FS_HZ),
    target_taps: int | None = None,
) -> FloatArray:
    """
    Nearest-neighbour zero-order-hold (ZOH) resampler (``RESAMPLE-48K`` paired failing control (b)):
    introduces ``sinc(f / fs_in)`` droop and folded alias images producing ``> 0.5 dB`` high-band
    (``4..8 kHz``) ripple/error compared with Kaiser-windowed sinc resampling.

    Args:
        ir          (FloatArray): Input HRIR array ``[M, 2, N_in]``.
        fs_in       (float):      Source sample rate, hertz.
        fs_out      (float):      Target sample rate, hertz.
        target_taps (int | None): Desired output tap count.
    Returns:
        FloatArray: ZOH-resampled HRIR array ``[M, 2, N_out]``.
    """
    n_in    = int(ir.shape[2])
    ratio   = fs_out / fs_in
    n_out   = target_taps if target_taps is not None else int(math.ceil(float(n_in) * ratio))
    src_idx = np.clip(
        np.floor(np.arange(n_out, dtype = np.float64) / ratio + 1.0e-12).astype(np.int64),
        0,
        n_in - 1,
    )
    return ir[:, :, src_idx].copy()


def highband_zoh_ripple_db(
    ir_zoh_48k:  FloatArray,
    ir_sinc_48k: FloatArray,
    fs_hz:       float = float(TARGET_FS_HZ),
) -> float:
    """
    Worst-case spectral magnitude discrepancy (dB) across ``[4 000 Hz, 8 000 Hz]`` between ZOH and
    Kaiser-windowed sinc ``48 kHz`` resampled HRIRs over the near ear of lateral horizontal entries.
    """
    n_fft  = 1_024
    freqs  = np.fft.rfftfreq(n_fft, d = 1.0 / fs_hz)
    band   = (freqs >= 4_000.0) & (freqs <= 8_000.0)
    worst  = 0.0
    sample = min(int(ir_zoh_48k.shape[0]), 64)
    step   = max(1, int(ir_zoh_48k.shape[0]) // sample)
    for idx in range(0, int(ir_zoh_48k.shape[0]), step):
        for ear in (0, 1):
            mag_s = np.abs(np.fft.rfft(ir_sinc_48k[idx, ear], n = n_fft))[band]
            mag_z = np.abs(np.fft.rfft(ir_zoh_48k[idx, ear], n = n_fft))[band]
            pk    = float(np.max(mag_s))
            if pk <= 1.0e-6:
                continue
            valid = mag_s >= 0.15 * pk
            if not np.any(valid):
                continue
            diff_db = np.abs(20.0 * np.log10((mag_z[valid] + 1.0e-15) / (mag_s[valid] + 1.0e-15)))
            worst   = max(worst, float(np.max(diff_db)))
    return worst


def window_taps(ir: FloatArray, target_taps: int) -> FloatArray:
    """
    Crops or zero-pads ``ir`` (``[M, 2, N]``) to ``target_taps`` around the global pre-onset with a
    raised-cosine tail taper so linear-phase or pre-delayed SOFA IRs keep their full main impulse
    and interaural onset differences intact.

    Args:
        ir          (FloatArray): Input HRIR array ``[M, 2, N]``.
        target_taps (int):        Output tap count (``16 ..= 256``).
    Returns:
        FloatArray: Windowed array ``[M, 2, target_taps]``.
    """
    m_cnt = int(ir.shape[0])
    n_in  = int(ir.shape[2])
    if n_in == target_taps:
        return ir.copy()
    if n_in < target_taps:
        out = np.zeros((m_cnt, 2, target_taps), dtype = np.float64)
        out[:, :, :n_in] = ir
        return out

    peaks     = np.max(np.abs(ir), axis = 2)
    safe_pk   = np.where(peaks > 1e-12, peaks, 1.0)
    above     = np.abs(ir) >= (0.05 * safe_pk[:, :, None])
    first_idx: NDArray[np.int64] = np.asarray(
        np.where(np.any(above, axis = 2), np.argmax(above, axis = 2), n_in // 2),
        dtype = np.int64,
    )
    global_onset = int(np.min(first_idx))
    pre_guard    = min(12, target_taps // 8)
    start        = max(0, min(n_in - target_taps, global_onset - pre_guard))

    cropped = ir[:, :, start:start + target_taps].copy()
    taper_n = min(16, target_taps // 6)
    if taper_n >= 2:
        u     = np.arange(taper_n, dtype = np.float64) / float(taper_n)
        taper = 0.5 * (1.0 + np.cos(math.pi * u))
        cropped[:, :, -taper_n:] *= taper[None, None, :]
    if start > 0:
        head_n = min(6, pre_guard)
        if head_n >= 2:
            u_h = np.arange(head_n, dtype = np.float64) / float(head_n)
            cropped[:, :, :head_n] *= (0.5 * (1.0 - np.cos(math.pi * u_h)))[None, None, :]
    return cropped


def select_compact710_grid(ds: RawHrtfDataset) -> RawHrtfDataset:
    """
    Subsamples a dense full-sphere dataset (such as 8 802-direction SADIE II ``D2``) onto the
    710-direction KEMAR spherical grid (``-40..+90 deg`` elevation, ``5 deg`` horizontal step) by
    exact nearest-unit-vector match.

    Args:
        ds (RawHrtfDataset): Input full-sphere dataset.
    Returns:
        RawHrtfDataset: 710-direction subset in canonical elevation-major order.
    """
    full = expand_symmetric_hemisphere(ds)
    src_vecs = _spherical_to_unit_vectors(full.azimuth_deg, full.elevation_deg)

    tgt_az: list[float] = []
    tgt_el: list[float] = []
    for el_deg, half_n in KEMAR_ELEVATIONS_DEG:
        if el_deg == 90:
            tgt_az.append(0.0)
            tgt_el.append(90.0)
            continue
        total_n = 2 * half_n if half_n in (36, 30, 18, 12, 6) else (2 * half_n - 1)
        if el_deg in (-40, 40):
            total_n = 56
        elif el_deg == 50:
            total_n = 45
        for k in range(total_n):
            tgt_az.append(round(360.0 * k / total_n, 4))
            tgt_el.append(float(el_deg))

    tgt_az_arr = np.array(tgt_az, dtype = np.float64)
    tgt_el_arr = np.array(tgt_el, dtype = np.float64)
    tgt_vecs   = _spherical_to_unit_vectors(tgt_az_arr, tgt_el_arr)
    dots       = tgt_vecs @ src_vecs.T
    used_mask  = np.zeros(int(src_vecs.shape[0]), dtype = np.bool_)
    chosen_list: list[int] = []
    for q_idx in range(int(tgt_vecs.shape[0])):
        row = dots[q_idx].copy()
        row[used_mask] = -2.0
        pick = int(np.argmax(row))
        if row[pick] <= -1.5:
            break
        chosen_list.append(pick)
        # Mark any source entry nearly coincident with `pick` so duplicates can never be emitted.
        coincident = (src_vecs @ src_vecs[pick]) >= (1.0 - 1.0e-8)
        used_mask |= coincident
    best_idx = np.array(chosen_list, dtype = np.int64)

    return RawHrtfDataset(
        azimuth_deg   = full.azimuth_deg[best_idx].copy(),
        elevation_deg = full.elevation_deg[best_idx].copy(),
        ir            = full.ir[best_idx].copy(),
        sample_rate   = full.sample_rate,
        licence_code  = full.licence_code,
        title         = full.title,
        symmetric_src = False,
    )


def _spherical_to_unit_vectors(az_right_deg: FloatArray, el_deg: FloatArray) -> FloatArray:
    """Unit vectors ``(x_right, y_forward, z_up)`` from clockwise-right azimuth & elevation."""
    az = np.radians(az_right_deg)
    el = np.radians(el_deg)
    ce = np.cos(el)
    return np.stack([ce * np.sin(az), ce * np.cos(az), np.sin(el)], axis = 1)


# =============================== CAVHRTF BINARY SERIALISER ================================

def _has_duplicate_directions(az_deg: FloatArray, el_deg: FloatArray) -> bool:
    """Whether any two directions lie within ``dot >= 1 - 1e-9`` on the unit sphere."""
    if len(az_deg) <= 1:
        return False
    vecs = _spherical_to_unit_vectors(az_deg, el_deg)
    dots = vecs @ vecs.T
    np.fill_diagonal(dots, -2.0)
    return bool(np.max(dots) >= 1.0 - 1.0e-9)


def encode_cavhrtf_bytes(
    azimuth_deg:   FloatArray,
    elevation_deg: FloatArray,
    ir_48k:        FloatArray,
    licence_code:  int,
    title:         str,
    storage:       int  = STORAGE_I16,
    symmetric:     bool = False,
) -> Result[bytes, ConvertError]:
    """
    Serialises a ``48 000 Hz`` dataset into Cavendish's deterministic little-endian ``.cavhrtf``
    binary format (``CAVH`` v1).

    Header layout (32 bytes fixed + ``meta_len`` UTF-8 bytes):
        ``0..4``   magic ``b"CAVH"``
        ``4..6``   version ``u16 = 1``
        ``6..7``   licence_code ``u8`` (``1`` = SADIE II Apache-2.0, ``2`` = MIT KEMAR)
        ``7..8``   storage ``u8`` (``1`` = quantised ``i16``, ``2`` = IEEE ``f32``)
        ``8..10``  flags ``u16`` (bit 0 = ``FLAG_SYMMETRIC_MIRROR``)
        ``10..14`` sample_rate_hz ``u32`` (``48 000``)
        ``14..16`` direction_count ``u16``
        ``16..18`` tap_count ``u16``
        ``18..22`` meta_len ``u32``
        ``22..30`` tap_scale ``f64`` (``> 0``; ``i16`` taps multiply by ``tap_scale``)
        ``30..32`` reserved ``u16 = 0``

    Followed by:
        - ``meta_utf8`` (``meta_len`` bytes),
        - ``direction_count`` pairs of ``(azimuth_right_deg: f32, elevation_deg: f32)``,
        - ``direction_count * 2 * tap_count`` little-endian ``i16`` or ``f32`` taps.

    Args:
        azimuth_deg   (FloatArray): ``[M]`` azimuths in ``[0, 360)``.
        elevation_deg (FloatArray): ``[M]`` elevations in ``[-90, 90]``.
        ir_48k        (FloatArray): ``[M, 2, T]`` impulse responses at ``48 000 Hz``.
        licence_code  (int):        ``LICENCE_*`` tag.
        title         (str):        Provenance and citation metadata string.
        storage       (int):        ``STORAGE_I16`` or ``STORAGE_F32``.
        symmetric     (bool):       Whether ``FLAG_SYMMETRIC_MIRROR`` is set.
    Returns:
        Result[bytes, ConvertError]: Encoded ``.cavhrtf`` bytes.
    """
    m_cnt, ears, t_cnt = ir_48k.shape
    if ears != 2 or not (1 <= m_cnt <= MAX_ENCODED_DIRS):
        return Err(
            InvalidDataset("directions", f"direction count {m_cnt} outside 1..={MAX_ENCODED_DIRS}")
        )
    if not (MIN_TAPS <= t_cnt <= MAX_TAPS):
        return Err(InvalidDataset("taps", f"tap count {t_cnt} outside {MIN_TAPS}..={MAX_TAPS}"))
    if not (np.all(np.isfinite(ir_48k)) and np.all(np.isfinite(azimuth_deg))
            and np.all(np.isfinite(elevation_deg))):
        return Err(InvalidDataset("ir", "non-finite value in HRIR taps or directions"))
    if np.any((elevation_deg < -90.0) | (elevation_deg > 90.0)):
        return Err(InvalidDataset("elevation", "elevation outside [-90, 90] deg"))
    az_mod = azimuth_deg % 360.0
    if symmetric and np.any((az_mod > 180.0 + 1.0e-5) & (az_mod < 360.0 - 1.0e-5)
                            & (np.abs(elevation_deg) < 89.999)):
        return Err(
            InvalidDataset("symmetric", "symmetric .cavhrtf must not store left-hemisphere azimuths")
        )
    if _has_duplicate_directions(az_mod, elevation_deg):
        return Err(InvalidDataset("directions", "duplicate directions in .cavhrtf"))

    meta_bytes = title.encode("utf-8")
    if len(meta_bytes) > 4_096:
        meta_bytes = meta_bytes[:4_096]
    flags = FLAG_SYMMETRIC_MIRROR if symmetric else 0

    peak = float(np.max(np.abs(ir_48k)))
    if peak <= 0.0 or peak > MAX_ABS_TAP:
        return Err(
            InvalidDataset("ir", f"peak HRIR tap magnitude {peak} outside (0, {MAX_ABS_TAP}]")
        )

    tap_scale = (peak / 32_767.0) if storage == STORAGE_I16 else 1.0
    header = struct.pack(
        "<4sHBBHIHHIdH",
        CAVHRTF_MAGIC,
        CAVHRTF_VERSION,
        licence_code,
        storage,
        flags,
        TARGET_FS_HZ,
        m_cnt,
        t_cnt,
        len(meta_bytes),
        tap_scale,
        0,
    )
    dirs_f32 = np.stack([azimuth_deg % 360.0, elevation_deg], axis = 1).astype("<f4").tobytes()
    if storage == STORAGE_I16:
        q_i16     = np.clip(np.rint(ir_48k / tap_scale), -32_767.0, 32_767.0).astype("<i2")
        taps_blob = q_i16.tobytes()
    elif storage == STORAGE_F32:
        taps_blob = ir_48k.astype("<f4").tobytes()
    else:
        return Err(InvalidDataset("storage", f"unknown storage format code {storage}"))

    return Ok(header + meta_bytes + dirs_f32 + taps_blob)


def decode_cavhrtf_bytes(blob: bytes) -> Result[RawHrtfDataset, ConvertError]:
    """
    Decodes a ``.cavhrtf`` byte buffer back into a ``RawHrtfDataset``, enforcing licence and bounds
    checks identically to ``cav_audio::hrtf::HrtfSet::from_cavhrtf_bytes``.

    Args:
        blob (bytes): Encoded ``.cavhrtf`` buffer.
    Returns:
        Result[RawHrtfDataset, ConvertError]: Decoded ``48 000 Hz`` dataset (expanded if symmetric).
    """
    if len(blob) < 32:
        return Err(InvalidDataset("header", "truncated .cavhrtf header (< 32 bytes)"))
    magic, ver, lic, storage, flags, fs_hz, m_cnt, t_cnt, meta_len, scale, _ = struct.unpack_from(
        "<4sHBBHIHHIdH", blob, 0,
    )
    if magic != CAVHRTF_MAGIC or ver != CAVHRTF_VERSION:
        return Err(InvalidDataset("magic", f"expected CAVH v1, got {magic!r} v{ver}"))
    if lic not in (LICENCE_SADIE2, LICENCE_MIT_KEMAR, LICENCE_SYNTHETIC):
        return Err(FlaggedLicence(f"0x{lic:02x}", "flagged or unverified licence tag in .cavhrtf"))
    if fs_hz != TARGET_FS_HZ:
        return Err(InvalidDataset("sample_rate_hz", f"expected {TARGET_FS_HZ} Hz, got {fs_hz} Hz"))
    if not (1 <= m_cnt <= MAX_ENCODED_DIRS) or not (MIN_TAPS <= t_cnt <= MAX_TAPS):
        return Err(InvalidDataset("bounds", f"invalid counts dirs={m_cnt}, taps={t_cnt}"))
    if not (math.isfinite(scale) and 0.0 < scale <= MAX_ABS_TAP) or meta_len > 4_096:
        return Err(InvalidDataset("scale", "invalid tap_scale or meta_len"))

    elem_bytes = 2 if storage == STORAGE_I16 else (4 if storage == STORAGE_F32 else 0)
    if elem_bytes == 0:
        return Err(InvalidDataset("storage", f"unsupported storage tag {storage}"))
    expected = 32 + meta_len + (m_cnt * 8) + (m_cnt * 2 * t_cnt * elem_bytes)
    if len(blob) != expected:
        return Err(InvalidDataset("length", f"expected {expected} bytes, got {len(blob)}"))

    pos   = 32
    title = blob[pos:pos + meta_len].decode("utf-8", errors = "replace")
    pos  += meta_len
    dirs  = np.frombuffer(blob[pos:pos + m_cnt * 8], dtype = "<f4").reshape(m_cnt, 2)
    pos  += m_cnt * 8
    if storage == STORAGE_I16:
        ir = np.frombuffer(blob[pos:], dtype = "<i2").astype(np.float64).reshape(m_cnt, 2, t_cnt) * scale
    else:
        ir = np.frombuffer(blob[pos:], dtype = "<f4").astype(np.float64).reshape(m_cnt, 2, t_cnt)

    az_f64 = dirs[:, 0].astype(np.float64)
    el_f64 = dirs[:, 1].astype(np.float64)
    if not (np.all(np.isfinite(az_f64)) and np.all(np.isfinite(el_f64)) and np.all(np.isfinite(ir))):
        return Err(InvalidDataset("ir", "non-finite direction or tap in .cavhrtf"))
    if np.any((el_f64 < -90.0) | (el_f64 > 90.0)):
        return Err(InvalidDataset("elevation", "elevation outside [-90, 90] deg"))
    pk_ir = float(np.max(np.abs(ir)))
    if pk_ir <= 0.0 or pk_ir > MAX_ABS_TAP:
        return Err(InvalidDataset("ir", f"decoded tap peak {pk_ir} outside (0, {MAX_ABS_TAP}]"))

    is_sym = bool(flags & FLAG_SYMMETRIC_MIRROR)
    az_mod = az_f64 % 360.0
    if is_sym and np.any((az_mod > 180.0 + 1.0e-5) & (az_mod < 360.0 - 1.0e-5)
                         & (np.abs(el_f64) < 89.999)):
        return Err(
            InvalidDataset("symmetric", "symmetric .cavhrtf stores left-hemisphere directions")
        )
    raw = RawHrtfDataset(
        azimuth_deg   = az_mod,
        elevation_deg = el_f64,
        ir            = ir,
        sample_rate   = float(fs_hz),
        licence_code  = lic,
        title         = title,
        symmetric_src = is_sym,
    )
    expanded = expand_symmetric_hemisphere(raw)
    if int(expanded.ir.shape[0]) > MAX_ENCODED_DIRS:
        return Err(InvalidDataset("directions", "expanded directions exceed MAX_ENCODED_DIRS"))
    if _has_duplicate_directions(expanded.azimuth_deg, expanded.elevation_deg):
        return Err(InvalidDataset("directions", "duplicate directions after expansion"))
    return Ok(expanded)


# ================================= E1..E5 AUDIT AT 48 KHZ =================================

def _lowpass_fir(sig: FloatArray, fc_hz: float, fs_hz: float, taps: int = 255) -> FloatArray:
    """Zero-phase Hamming-windowed sinc low-pass filter matching ``audio_hrtf.py``."""
    t = np.arange(taps, dtype = np.float64) - 0.5 * float(taps - 1)
    h = np.sinc(2.0 * fc_hz / fs_hz * t) * np.hamming(taps) * (2.0 * fc_hz / fs_hz)
    h = h / float(np.sum(h))
    return np.asarray(np.convolve(sig, h, mode = "same"), dtype = np.float64)


def estimate_itd_us(
    pair:     FloatArray,
    fs_hz:    float      = float(TARGET_FS_HZ),
    fc_hz:    float      = 1_500.0,
    upsample: int        = 16,
    max_lag:  int | None = None,
) -> float:
    """
    Interaural time difference (``tau_left - tau_right``, microseconds; positive when the source is
    on the listener's right so the right ear arrives earlier) via ``1.5 kHz`` low-pass and ``16x``
    FFT-upsampled cross-correlation (``docs/research/audio/audio_hrtf.py`` ``itd_us``).

    Args:
        pair     (FloatArray): ``[2, N]`` stereo HRIR or rendered binaural signal.
        fs_hz    (float):      Sample rate, hertz.
        fc_hz    (float):      Low-pass cutoff frequency, hertz (``1 500 Hz``).
        upsample (int):        FFT zero-padding upsample ratio (``16``).
        max_lag  (int | None): Search window in upsampled samples (defaults to ``N * upsample``).
    Returns:
        float: Estimated ITD in microseconds.
    """
    left_lp  = _lowpass_fir(pair[0], fc_hz, fs_hz)
    right_lp = _lowpass_fir(pair[1], fc_hz, fs_hz)
    n        = len(left_lp)
    n_up     = n * upsample

    def _ups(x: FloatArray) -> FloatArray:
        spec = np.fft.rfft(x, n = n)
        pad  = np.zeros(n_up // 2 + 1, dtype = np.complex128)
        pad[:len(spec)] = spec
        return np.fft.irfft(pad, n = n_up) * float(upsample)

    l_up  = _ups(left_lp)
    r_up  = _ups(right_lp)
    m_fft = 2 * n_up
    cc    = np.fft.irfft(np.fft.rfft(l_up, n = m_fft) * np.conj(np.fft.rfft(r_up, n = m_fft)), n = m_fft)
    win   = n_up if max_lag is None else min(n_up, max_lag)
    seg   = np.concatenate([cc[-win:], cc[:win]])
    lag   = int(np.argmax(seg)) - win
    return float(lag) / (float(upsample) * fs_hz) * 1.0e6


def band_level_db(sig: FloatArray, f0_hz: float, fs_hz: float, n_fft: int | None = None) -> float:
    """Octave-band power level in dB across ``[f0 / sqrt(2), f0 * sqrt(2))``."""
    fft_len = max(1_024, len(sig)) if n_fft is None else n_fft
    spec_sq = np.abs(np.fft.rfft(sig, n = fft_len)) ** 2
    freqs   = np.fft.rfftfreq(fft_len, d = 1.0 / fs_hz)
    sel     = (freqs >= f0_hz / math.sqrt(2.0)) & (freqs < f0_hz * math.sqrt(2.0))
    return 10.0 * math.log10(float(np.sum(spec_sq[sel])) + 1.0e-30)


def estimate_ild_db(
    pair:  FloatArray,
    f0_hz: float,
    fs_hz: float      = float(TARGET_FS_HZ),
    n_fft: int | None = None,
) -> float:
    """Right-ear minus left-ear octave-band ILD in dB (positive when right ear is louder)."""
    return band_level_db(pair[1], f0_hz, fs_hz, n_fft) - band_level_db(pair[0], f0_hz, fs_hz, n_fft)


def _minimum_phase_padded(ear_ir: FloatArray, pre_pad: int = 20, n_fft: int = 1_024) -> FloatArray:
    """Minimum-phase reconstruction of ``ear_ir`` via real cepstrum with a ``pre_pad`` guard."""
    spec    = np.fft.fft(ear_ir, n = n_fft)
    log_mag = 0.5 * np.log(np.maximum(np.abs(spec) ** 2, 1.0e-24))
    cep     = np.fft.ifft(log_mag).real
    win     = np.zeros(n_fft, dtype = np.float64)
    win[0]  = 1.0
    win[1:n_fft // 2] = 2.0
    win[n_fft // 2]   = 1.0
    hm      = np.fft.ifft(np.exp(np.fft.fft(cep * win))).real
    out_len = len(ear_ir)
    out     = np.zeros(out_len, dtype = np.float64)
    keep    = max(0, out_len - pre_pad)
    out[pre_pad:pre_pad + keep] = hm[:keep]
    return out


def _fractional_shift_kaiser(ear_ir: FloatArray, shift_samples: float) -> FloatArray:
    """Shifts ``ear_ir`` by ``shift_samples`` (positive delays later) using a Kaiser sinc kernel."""
    n    = len(ear_ir)
    idx  = np.arange(n, dtype = np.float64)
    diff = (idx[:, None] - shift_samples) - idx[None, :]
    half = 24.0
    mask = np.abs(diff) <= half
    u    = np.where(mask, diff / half, 0.0)
    win  = np.where(mask, np.i0(8.0 * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / np.i0(8.0), 0.0)
    kern = np.sinc(diff) * win
    return kern @ ear_ir


def time_aligned_blend(
    pair_a:   FloatArray,
    pair_b:   FloatArray,
    weight_b: float,
    fs_hz:    float,
) -> FloatArray:
    """
    Kistler & Wightman (1992) time-aligned minimum-phase HRIR interpolation between ``pair_a`` and
    ``pair_b``: decomposes each ear into its minimum-phase impulse response plus pure interaural
    onset delay, blends the minimum-phase waveforms, and reinserts the blended excess ITD.
    """
    wa   = 1.0 - weight_b
    wb   = weight_b
    pad  = min(24, max(8, pair_a.shape[1] // 6))
    la   = _minimum_phase_padded(pair_a[0], pre_pad = pad)
    ra   = _minimum_phase_padded(pair_a[1], pre_pad = pad)
    lb   = _minimum_phase_padded(pair_b[0], pre_pad = pad)
    rb   = _minimum_phase_padded(pair_b[1], pre_pad = pad)
    lm   = wa * la + wb * lb
    rm   = wa * ra + wb * rb
    target_itd_s = (wa * estimate_itd_us(pair_a, fs_hz) + wb * estimate_itd_us(pair_b, fs_hz)) \
        * 1.0e-6 * fs_hz
    mp_itd_s     = estimate_itd_us(np.stack([lm, rm]), fs_hz) * 1.0e-6 * fs_hz
    excess_s     = target_itd_s - mp_itd_s
    return np.stack([
        _fractional_shift_kaiser(lm, +0.5 * excess_s),
        _fractional_shift_kaiser(rm, -0.5 * excess_s),
    ])


def real_sh_matrix(az_deg: FloatArray, el_deg: FloatArray, order: int) -> FloatArray:
    """Orthonormal real spherical harmonics (ACN/N3D, matching ``audio_hrtf.py`` ``sh_matrix``)."""
    th = np.radians(90.0 - el_deg)
    ph = np.radians(az_deg)
    x  = np.cos(th)
    s  = np.sin(th)
    p_leg: dict[tuple[int, int], FloatArray] = {(0, 0): np.ones_like(x)}
    for m in range(1, order + 1):
        p_leg[(m, m)] = float(2 * m - 1) * s * p_leg[(m - 1, m - 1)]
    for m in range(0, order):
        p_leg[(m + 1, m)] = float(2 * m + 1) * x * p_leg[(m, m)]
    for m in range(0, order + 1):
        for deg_l in range(m + 2, order + 1):
            num = (
                float(2 * deg_l - 1) * x * p_leg[(deg_l - 1, m)]
                - float(deg_l + m - 1) * p_leg[(deg_l - 2, m)]
            )
            p_leg[(deg_l, m)] = num / float(deg_l - m)
    cols: list[FloatArray] = []
    for deg_l in range(order + 1):
        for m in range(-deg_l, deg_l + 1):
            mm  = abs(m)
            nrm = math.sqrt(
                (2 * deg_l + 1) / (4.0 * math.pi)
                * math.factorial(deg_l - mm) / math.factorial(deg_l + mm)
            )
            trig = np.cos(float(mm) * ph) if m >= 0 else np.sin(float(mm) * ph)
            scale = 1.0 if m == 0 else math.sqrt(2.0)
            cols.append(nrm * p_leg[(deg_l, mm)] * trig * scale)
    return np.stack(cols, axis = 1)


def _lookup_nearest_horizontal(ds: RawHrtfDataset, az_target_deg: float) -> FloatArray:
    """Nearest HRIR pair at ``(elevation = 0 deg, azimuth = az_target_deg)``."""
    vecs = _spherical_to_unit_vectors(ds.azimuth_deg, ds.elevation_deg)
    tgt  = _spherical_to_unit_vectors(
        np.array([az_target_deg], dtype = np.float64),
        np.array([0.0], dtype = np.float64),
    )[0]
    idx  = int(np.argmax(vecs @ tgt))
    return ds.ir[idx]


def audit_dataset_48k(
    ds_48k:   RawHrtfDataset,
    src_raw:  RawHrtfDataset | None = None,
    verbose:  bool                  = True,
) -> AuditMetrics:
    """
    Runs the complete ``E1``--``E5`` audit on a ``48 000 Hz`` dataset (and compares against
    ``src_raw`` before resampling when provided).

    Args:
        ds_48k  (RawHrtfDataset):        Full-sphere ``48 000 Hz`` dataset.
        src_raw (RawHrtfDataset | None): Optional pre-resample dataset for drift check.
        verbose (bool):                  Print formatted ``E1``--``E5`` summary lines.
    Returns:
        AuditMetrics: Measured ``48 000 Hz`` validation figures.
    """
    full   = expand_symmetric_hemisphere(ds_48k)
    fs_hz  = full.sample_rate
    az_grid = np.arange(0, 181, 5, dtype = np.float64)
    itd_48  = np.array(
        [estimate_itd_us(_lookup_nearest_horizontal(full, float(a)), fs_hz) for a in az_grid],
        dtype = np.float64,
    )
    th      = np.radians(az_grid)
    base    = th + np.sin(th)
    use     = az_grid <= 90.0
    k_fit   = float(np.sum(itd_48[use] * base[use]) / np.sum(base[use] ** 2)) / 1.0e6
    a_cm    = k_fit * SOUND_SPEED_M_S * 100.0
    az_eff  = np.where(az_grid <= 90.0, az_grid, 180.0 - az_grid)
    te      = np.radians(az_eff)
    model   = k_fit * (te + np.sin(te)) * 1.0e6
    w_rms   = float(np.sqrt(np.mean((itd_48 - model) ** 2)))

    h90         = _lookup_nearest_horizontal(full, 90.0)
    itd_90      = estimate_itd_us(h90, fs_hz)
    ild_4k_90   = estimate_ild_db(h90, 4_000.0, fs_hz, 1_024)
    ild_500_90  = estimate_ild_db(h90, 500.0, fs_hz, 1_024)

    res_itd_rms = 0.0
    res_ild_rms = 0.0
    if src_raw is not None:
        src_full = expand_symmetric_hemisphere(src_raw)
        itd_src  = np.array([
            estimate_itd_us(_lookup_nearest_horizontal(src_full, float(a)), src_full.sample_rate)
            for a in az_grid
        ])
        res_itd_rms = float(np.sqrt(np.mean((itd_48 - itd_src) ** 2)))
        ild_diffs: list[float] = []
        for f0 in (500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0):
            for az_pt in (0.0, 30.0, 60.0, 90.0, 120.0):
                d_48  = estimate_ild_db(_lookup_nearest_horizontal(full, az_pt), f0, fs_hz, 1_024)
                d_src = estimate_ild_db(
                    _lookup_nearest_horizontal(src_full, az_pt), f0, src_full.sample_rate, 1_024,
                )
                ild_diffs.append(d_48 - d_src)
        res_ild_rms = float(np.sqrt(np.mean(np.square(ild_diffs))))

    rng      = np.random.default_rng(11)
    win_len  = 131_072
    skip     = 1_024
    noise    = rng.normal(size = skip + win_len + 512).astype(np.float64)
    e3_itd_max = 0.0
    e3_ild_max = 0.0
    e3_lines: list[str] = []
    for az_pt in (30.0, 60.0, 90.0):
        hp    = _lookup_nearest_horizontal(full, az_pt)
        y_out: FloatArray = np.asarray(
            np.stack([
                np.convolve(noise, hp[0])[skip:skip + win_len],
                np.convolve(noise, hp[1])[skip:skip + win_len],
            ]),
            dtype = np.float64,
        )
        itd_ref = estimate_itd_us(hp, fs_hz)
        itd_out = estimate_itd_us(y_out, fs_hz, max_lag = 2_000)
        ild_ref = estimate_ild_db(hp, 4_000.0, fs_hz, win_len)
        ild_out = estimate_ild_db(y_out, 4_000.0, fs_hz, win_len)
        e3_itd_max = max(e3_itd_max, abs(itd_out - itd_ref))
        e3_ild_max = max(e3_ild_max, abs(ild_out - ild_ref))
        e3_lines.append(
            f"E3  az {az_pt:4.0f}: ITD hrir {itd_ref:6.1f} us, out {itd_out:6.1f} us "
            f"(diff {itd_out - itd_ref:+5.2f}); ILD(4k) hrir {ild_ref:+6.2f} dB, "
            f"out {ild_out:+6.2f} dB (diff {ild_out - ild_ref:+5.3f})"
        )

    h60 = _lookup_nearest_horizontal(full, 60.0)
    e4_naive_comb_60  = 0.0
    e4_naive_itd_120  = 0.0
    e4_align_comb_60  = 0.0
    e4_align_itd_120  = 0.0
    e4_lines: list[str] = []
    for a1, a2 in ((55.0, 65.0), (45.0, 75.0), (30.0, 90.0), (0.0, 120.0)):
        pa    = _lookup_nearest_horizontal(full, a1)
        pb    = _lookup_nearest_horizontal(full, a2)
        naive = 0.5 * (pa + pb)
        align = time_aligned_blend(pa, pb, 0.5, fs_hz)
        mean_itd = 0.5 * (estimate_itd_us(pa, fs_hz) + estimate_itd_us(pb, fs_hz))
        incoh_db = 10.0 * math.log10(0.5 * (
            10.0 ** (band_level_db(pa[1], 4_000.0, fs_hz, 1_024) / 10.0)
            + 10.0 ** (band_level_db(pb[1], 4_000.0, fs_hz, 1_024) / 10.0)
        ))
        n_err = estimate_itd_us(naive, fs_hz) - estimate_itd_us(h60, fs_hz)
        a_err = estimate_itd_us(align, fs_hz) - mean_itd
        n_cmb = band_level_db(naive[1], 4_000.0, fs_hz, 1_024) - incoh_db
        a_cmb = band_level_db(align[1], 4_000.0, fs_hz, 1_024) - incoh_db
        n_v60 = band_level_db(naive[1], 4_000.0, fs_hz, 1_024) \
            - band_level_db(h60[1], 4_000.0, fs_hz, 1_024)
        a_v60 = band_level_db(align[1], 4_000.0, fs_hz, 1_024) \
            - band_level_db(h60[1], 4_000.0, fs_hz, 1_024)
        delta = int(round(a2 - a1))
        if delta == 60:
            e4_naive_comb_60 = n_cmb
            e4_align_comb_60 = a_cmb
        elif delta == 120:
            e4_naive_itd_120 = n_err
            e4_align_itd_120 = a_err
        e4_lines.append(
            f"    Delta {delta:3d} deg: naive(ITD_err={n_err:+6.1f} us, comb={n_cmb:+5.2f} dB, "
            f"vs60={n_v60:+5.2f} dB) | aligned(ITD_vs_mean={a_err:+5.2f} us, "
            f"comb={a_cmb:+5.2f} dB, vs60={a_v60:+5.2f} dB)"
        )

    is_held: NDArray[np.bool_] = (np.abs(full.elevation_deg) < 0.5) \
        & (np.abs(np.mod(full.azimuth_deg, 10.0)) < 0.5)
    if int(np.sum(is_held)) < 8 or int(np.sum(~is_held)) < 32:
        idx_all = np.arange(int(full.ir.shape[0]), dtype = np.int64)
        is_held = np.asarray(
            (np.abs(full.elevation_deg) < 2.5) & ((idx_all % 6) == 0),
            dtype = np.bool_,
        )

    train_m = ~is_held
    held_m  = is_held
    y_train = full.ir[train_m].reshape(int(np.sum(train_m)), -1)
    sh_rms: dict[int, float] = {}
    e5_lines: list[str]      = []
    for order in (1, 2, 3, 5):
        b_tr = real_sh_matrix(full.azimuth_deg[train_m], full.elevation_deg[train_m], order)
        b_te = real_sh_matrix(full.azimuth_deg[held_m], full.elevation_deg[held_m], order)
        gram = b_tr.T @ b_tr + 1.0e-3 * np.eye(b_tr.shape[1], dtype = np.float64)
        coef = np.linalg.solve(gram, b_tr.T @ y_train)
        rec  = (b_te @ coef).reshape(-1, 2, full.ir.shape[2])
        errs = [
            estimate_itd_us(rec[k], fs_hz) - estimate_itd_us(full.ir[held_m][k], fs_hz)
            for k in range(rec.shape[0])
        ]
        rms_o = float(np.sqrt(np.mean(np.square(errs))))
        sh_rms[order] = rms_o
        e5_lines.append(
            f"    order {order}: {b_tr.shape[1]:2d} ch  ITD RMS {rms_o:6.1f} us  "
            f"max {float(np.max(np.abs(errs))):6.1f} us"
        )

    if verbose:
        print(
            f"48k audit: {full.ir.shape[0]} dirs, {full.ir.shape[2]} taps @ {fs_hz:.0f} Hz | "
            f"az90 ITD={itd_90:+.1f} us, ILD(4k)={ild_4k_90:+.2f} dB, ILD(500)={ild_500_90:+.2f} dB"
        )
        print(
            f"E1  Woodworth a={a_cm:.2f} cm, RMS={w_rms:.1f} us | "
            f"48k-vs-src ITD RMS={res_itd_rms:.2f} us, ILD RMS={res_ild_rms:.3f} dB"
        )
        for line in e3_lines:
            print(line)
        print("E4  midpoint az=60 interpolation (naive sample-wise vs time-aligned):")
        for line in e4_lines:
            print(line)
        print("E5  held-out spherical-harmonic HRIR reconstruction:")
        for line in e5_lines:
            print(line)

    return AuditMetrics(
        directions           = int(full.ir.shape[0]),
        taps                 = int(full.ir.shape[2]),
        woodworth_radius_cm  = a_cm,
        woodworth_rms_us     = w_rms,
        itd_az90_us          = itd_90,
        ild_4k_az90_db       = ild_4k_90,
        ild_500_az90_db      = ild_500_90,
        e3_max_itd_diff_us   = e3_itd_max,
        e3_max_ild_diff_db   = e3_ild_max,
        e4_naive_comb_60_db  = e4_naive_comb_60,
        e4_naive_itd_120_us  = e4_naive_itd_120,
        e4_align_comb_60_db  = e4_align_comb_60,
        e4_align_itd_120_us  = e4_align_itd_120,
        e5_order1_itd_rms_us = sh_rms[1],
        e5_order2_itd_rms_us = sh_rms[2],
        e5_order3_itd_rms_us = sh_rms[3],
        resample_itd_rms_us  = res_itd_rms,
        resample_ild_rms_db  = res_ild_rms,
    )


def verify_audit_gates(
    metrics:             AuditMetrics,
    src_raw:             RawHrtfDataset | None = None,
    check_ild_magnitude: bool                  = True,
) -> list[str]:
    """
    Enforces the pre-registered ``RESAMPLE-48K`` (``E1``--``E5``) pass criteria and paired failing
    controls on ``metrics`` (and ``src_raw`` when resampling occurred), returning human-readable
    failure descriptions (empty list when every gate holds).
    """
    failures: list[str] = []
    if metrics.woodworth_rms_us > 40.0:
        failures.append(f"E1 Woodworth RMS {metrics.woodworth_rms_us:.2f} us > 40.0 us")
    if check_ild_magnitude:
        if metrics.ild_4k_az90_db < 8.0:
            failures.append(f"E2 az=90 4 kHz ILD {metrics.ild_4k_az90_db:.2f} dB < 8.0 dB")
        if not (2.0 <= metrics.ild_500_az90_db <= 8.0):
            failures.append(
                f"E2 az=90 500 Hz ILD {metrics.ild_500_az90_db:.2f} dB outside 2.0..8.0 dB"
            )
    one_16th_us = 1.0e6 / (16.0 * float(TARGET_FS_HZ))
    if metrics.e3_max_itd_diff_us > one_16th_us + 1.0e-6:
        failures.append(
            f"E3 white-noise ITD diff {metrics.e3_max_itd_diff_us:.3f} us > {one_16th_us:.3f} us"
        )
    if metrics.e3_max_ild_diff_db > 0.10:
        failures.append(f"E3 white-noise 4 kHz ILD diff {metrics.e3_max_ild_diff_db:.3f} dB > 0.10 dB")
    if metrics.e4_align_comb_60_db < -1.5:
        failures.append(f"E4 Delta=60 aligned comb {metrics.e4_align_comb_60_db:.2f} dB < -1.5 dB")
    if metrics.e4_naive_comb_60_db >= -4.0:
        failures.append(
            f"E4 control (sample-wise Delta=60) comb {metrics.e4_naive_comb_60_db:.2f} dB >= -4.0 dB"
        )
    if abs(metrics.e4_naive_itd_120_us) <= 150.0:
        failures.append(
            f"E4 control (sample-wise Delta=120) ITD err {metrics.e4_naive_itd_120_us:.1f} us <= 150 us"
        )
    if metrics.e5_order3_itd_rms_us > 15.0:
        failures.append(f"E5 Order-3 ITD RMS {metrics.e5_order3_itd_rms_us:.2f} us > 15.0 us")
    if metrics.e5_order1_itd_rms_us <= 100.0:
        failures.append(
            f"E5 control (Order-1 ITD RMS) {metrics.e5_order1_itd_rms_us:.2f} us <= 100.0 us"
        )

    if src_raw is not None and abs(src_raw.sample_rate - float(TARGET_FS_HZ)) > 1.0:
        if metrics.resample_itd_rms_us > 15.0:
            failures.append(
                f"RESAMPLE-48K ITD drift {metrics.resample_itd_rms_us:.2f} us > 15.0 us"
            )
        if metrics.resample_ild_rms_db > 0.20:
            failures.append(
                f"RESAMPLE-48K 25-pt ILD drift {metrics.resample_ild_rms_db:.3f} dB > 0.20 dB"
            )
        # Paired failing control (a): header lie (src_raw taps as 48 kHz) shifts 90 deg ITD > 50 us.
        src_full   = expand_symmetric_hemisphere(src_raw)
        h90_src    = _lookup_nearest_horizontal(src_full, 90.0)
        itd90_true = estimate_itd_us(h90_src, src_raw.sample_rate)
        itd90_lie  = estimate_itd_us(h90_src, float(TARGET_FS_HZ))
        lie_shift  = abs(itd90_lie - itd90_true)
        if lie_shift <= 50.0:
            failures.append(
                f"RESAMPLE-48K control (a) header-lie 90-deg ITD shift {lie_shift:.2f} us <= 50.0 us"
            )
        # Paired failing control (b): nearest-neighbour ZOH resampling degrades 4..8 kHz by > 0.5 dB.
        ir_sinc = resample_ir_kaiser_sinc(
            src_raw.ir[:min(64, int(src_raw.ir.shape[0]))],
            src_raw.sample_rate,
            float(TARGET_FS_HZ),
            metrics.taps,
        )
        ir_zoh = resample_ir_zoh(
            src_raw.ir[:min(64, int(src_raw.ir.shape[0]))],
            src_raw.sample_rate,
            float(TARGET_FS_HZ),
            metrics.taps,
        )
        zoh_err_db = highband_zoh_ripple_db(ir_zoh, ir_sinc, float(TARGET_FS_HZ))
        if zoh_err_db <= 0.50:
            failures.append(
                f"RESAMPLE-48K control (b) ZOH 4..8 kHz ripple {zoh_err_db:.3f} dB <= 0.50 dB"
            )
    return failures


# ================================== CONVERSION PIPELINE ===================================

def convert_hrtf(
    input_path:  Path,
    requested:   str        = "auto",
    storage:     int        = STORAGE_I16,
    grid:        str        = "full",
    target_taps: int | None = None,
    symmetric:   bool       = False,
) -> Result[tuple[bytes, RawHrtfDataset, RawHrtfDataset], ConvertError]:
    """
    Loads ``input_path`` (``.sofa``, ``compact.zip``, or KEMAR folder), validates its open licence,
    resamples/windows to ``48 000 Hz``, and encodes deterministic ``.cavhrtf`` bytes.

    Args:
        input_path  (Path):       Input dataset path.
        requested   (str):        ``--licence`` tag.
        storage     (int):        ``STORAGE_I16`` or ``STORAGE_F32``.
        grid        (str):        ``full`` or ``compact710``.
        target_taps (int | None): Desired tap count at ``48 000 Hz``.
        symmetric   (bool):       Store right hemisphere only when symmetric.
    Returns:
        Result[tuple[bytes, RawHrtfDataset, RawHrtfDataset], ConvertError]:
            ``(cavhrtf_bytes, dataset_48k_full, raw_source_dataset)``.
    """
    if input_path.is_file() and input_path.suffix.lower() == ".sofa":
        loaded = load_sofa_file(input_path, requested = requested)
    else:
        loaded = load_kemar_compact(input_path, requested = requested)
    if not isinstance(loaded, Ok):
        return Err(loaded.error)
    src_raw = loaded.value

    work = select_compact710_grid(src_raw) if grid == "compact710" else src_raw
    if symmetric and not work.symmetric_src:
        keep   = work.azimuth_deg <= 180.0 + 1e-6
        az_sub = work.azimuth_deg[keep].copy()
        el_sub = work.elevation_deg[keep].copy()
        ir_sub = work.ir[keep].copy()
        median = (np.abs(az_sub) < 1e-5) | (np.abs(az_sub - 180.0) < 1e-5) \
            | (np.abs(np.abs(el_sub) - 90.0) < 1e-5)
        if np.any(median):
            mono = 0.5 * (ir_sub[median, 0, :] + ir_sub[median, 1, :])
            ir_sub[median, 0, :] = mono
            ir_sub[median, 1, :] = mono
        work = RawHrtfDataset(
            azimuth_deg   = az_sub,
            elevation_deg = el_sub,
            ir            = ir_sub,
            sample_rate   = work.sample_rate,
            licence_code  = work.licence_code,
            title         = work.title,
            symmetric_src = True,
        )
    elif not symmetric and work.symmetric_src:
        work = expand_symmetric_hemisphere(work)

    default_taps = 128 if abs(work.sample_rate - TARGET_FS_HZ) < 1e-6 else int(
        min(MAX_TAPS, math.ceil(work.ir.shape[2] * float(TARGET_FS_HZ) / work.sample_rate))
    )
    out_taps = target_taps if target_taps is not None else default_taps
    ir_48k   = resample_ir_kaiser_sinc(
        work.ir,
        fs_in       = work.sample_rate,
        fs_out      = float(TARGET_FS_HZ),
        target_taps = out_taps,
    )

    changes: list[str] = []
    if grid == "compact710" and int(src_raw.ir.shape[0]) != 710:
        changes.append(f"compact710 subset from {src_raw.ir.shape[0]} dirs")
    if abs(src_raw.sample_rate - float(TARGET_FS_HZ)) > 1.0:
        changes.append(f"resampled {src_raw.sample_rate:.0f}->48000 Hz")
    if out_taps != int(src_raw.ir.shape[2]):
        changes.append(f"windowed {src_raw.ir.shape[2]}->{out_taps} taps")
    if symmetric and not src_raw.symmetric_src:
        changes.append("right-hemisphere mirror + median/pole mono average")
    changes.append("i16 quantised" if storage == STORAGE_I16 else "f32 encoded")
    mod_title = f"{work.title} [modified: {', '.join(changes)}]"

    ds_48k_stored = RawHrtfDataset(
        azimuth_deg   = work.azimuth_deg,
        elevation_deg = work.elevation_deg,
        ir            = ir_48k,
        sample_rate   = float(TARGET_FS_HZ),
        licence_code  = work.licence_code,
        title         = mod_title,
        symmetric_src = work.symmetric_src,
    )
    enc = encode_cavhrtf_bytes(
        azimuth_deg   = ds_48k_stored.azimuth_deg,
        elevation_deg = ds_48k_stored.elevation_deg,
        ir_48k        = ds_48k_stored.ir,
        licence_code  = ds_48k_stored.licence_code,
        title         = ds_48k_stored.title,
        storage       = storage,
        symmetric     = ds_48k_stored.symmetric_src,
    )
    if not isinstance(enc, Ok):
        return Err(enc.error)
    dec = decode_cavhrtf_bytes(enc.value)
    if not isinstance(dec, Ok):
        return Err(dec.error)
    return Ok((enc.value, dec.value, src_raw))


# ======================================= SELF-TEST ========================================

def _synthetic_kemar_44k() -> RawHrtfDataset:
    """Builds a 710-direction 44.1 kHz synthetic Woodworth + minimum-phase head-shadow dataset."""
    az_list: list[float] = []
    el_list: list[float] = []
    for el_deg, half_n in KEMAR_ELEVATIONS_DEG:
        if el_deg == 90:
            az_list.append(0.0)
            el_list.append(90.0)
            continue
        for k in range(half_n):
            az = 180.0 * k / max(1, half_n - 1) if half_n not in (36, 30, 18, 12, 6) \
                else 180.0 * k / half_n
            az_list.append(min(180.0, az))
            el_list.append(float(el_deg))
        if half_n in (36, 30, 18, 12, 6):
            az_list.append(180.0)
            el_list.append(float(el_deg))

    fs_in  = KEMAR_SOURCE_FS_HZ
    n_taps = 128
    m_cnt  = len(az_list)
    ir     = np.zeros((m_cnt, 2, n_taps), dtype = np.float64)
    idx_t  = np.arange(n_taps, dtype = np.float64)
    a_head = 0.1024

    a_lp = math.exp(-2.0 * math.pi * 220.0 / fs_in)
    a_hi = math.exp(-2.0 * math.pi * 1_800.0 / fs_in)
    for i in range(m_cnt):
        az_r  = math.radians(az_list[i])
        el_r  = math.radians(el_list[i])
        u     = math.cos(el_r) * math.sin(az_r)
        th    = math.asin(max(0.0, min(1.0, abs(u))))
        itd   = math.copysign((a_head / SOUND_SPEED_M_S) * (th + abs(u)), u) * fs_in
        tau_l = 36.0 + 0.5 * itd
        tau_r = 36.0 - 0.5 * itd
        for ear, tau, signed_near in ((0, tau_l, -u), (1, tau_r, +u)):
            dt   = idx_t - tau
            loc  = np.where(np.abs(dt) <= 18.0, 0.5 * (1.0 + np.cos(math.pi * dt / 18.0)), 0.0)
            base = np.sinc(dt) * loc
            dt_p = idx_t - (tau + 9.3 * signed_near)
            locp = np.where(np.abs(dt_p) <= 18.0, 0.5 * (1.0 + np.cos(math.pi * dt_p / 18.0)), 0.0)
            pinn = np.sinc(dt_p) * locp
            lp_s  = np.zeros(n_taps, dtype = np.float64)
            mid_s = np.zeros(n_taps, dtype = np.float64)
            hi_p  = np.zeros(n_taps, dtype = np.float64)
            s1    = 0.0
            s2    = 0.0
            sp    = 0.0
            for k_t in range(n_taps):
                x_k = float(base[k_t])
                p_k = float(pinn[k_t])
                s1  = a_lp * s1 + (1.0 - a_lp) * x_k
                s2  = a_hi * s2 + (1.0 - a_hi) * x_k
                sp  = a_hi * sp + (1.0 - a_hi) * p_k
                lp_s[k_t]  = s1
                mid_s[k_t] = s2 - s1
                hi_p[k_t]  = p_k - sp
            g_m  = 10.0 ** ((2.7 * signed_near) / 20.0)
            g_h  = 10.0 ** ((6.8 * signed_near) / 20.0)
            ir[i, ear] = lp_s + g_m * mid_s + g_h * hi_p

    return RawHrtfDataset(
        azimuth_deg   = np.array(az_list, dtype = np.float64),
        elevation_deg = np.array(el_list, dtype = np.float64),
        ir            = ir,
        sample_rate   = fs_in,
        licence_code  = LICENCE_SYNTHETIC,
        title         = "Synthetic 44.1 kHz spherical head",
        symmetric_src = True,
    )


def self_test() -> int:
    """
    Verifies licence refusals (``CIPIC``, ``HUTUBS``, ``SteamAudio``, ``Unverified``), ``44.1 ->
    48 kHz`` Kaiser-sinc resampling, ``.cavhrtf`` round-trip encoding, and the header-lie control.

    Returns:
        int: 0 when every check and failing control arm behaves as specified; 1 otherwise.
    """
    for bad_tag in ("cipic", "hutubs", "steam-audio", "unknown- dataset"):
        res = classify_licence(bad_tag, "")
        if isinstance(res, Ok):
            print(f"self-test FAILED: `{bad_tag}` was accepted instead of flagged")
            return 1
    if isinstance(classify_licence("auto", "random_file.sofa"), Ok):
        print("self-test FAILED: unverified auto metadata was accepted")
        return 1
    if not classify_licence("sadie2", "SADIE II Apache License 2.0").is_ok():
        print("self-test FAILED: valid SADIE II Apache-2.0 refused")
        return 1
    if not classify_licence("mit-kemar", "MIT KEMAR").is_ok():
        print("self-test FAILED: valid MIT KEMAR refused")
        return 1

    syn_44 = _synthetic_kemar_44k()
    ir_48  = resample_ir_kaiser_sinc(syn_44.ir, syn_44.sample_rate, float(TARGET_FS_HZ), 140)
    enc    = encode_cavhrtf_bytes(
        syn_44.azimuth_deg,
        syn_44.elevation_deg,
        ir_48,
        LICENCE_SYNTHETIC,
        syn_44.title,
        storage   = STORAGE_I16,
        symmetric = True,
    )
    if not isinstance(enc, Ok):
        print(f"self-test FAILED: encode_cavhrtf_bytes refused valid data: {enc.error}")
        return 1
    dec = decode_cavhrtf_bytes(enc.value)
    if not isinstance(dec, Ok):
        print(f"self-test FAILED: decode_cavhrtf_bytes failed: {dec.error}")
        return 1

    metrics  = audit_dataset_48k(dec.value, src_raw = syn_44, verbose = False)
    failures = verify_audit_gates(metrics, src_raw = syn_44, check_ild_magnitude = True)
    if failures:
        print("self-test FAILED audit gates:\n  " + "\n  ".join(failures))
        return 1

    header_lie = RawHrtfDataset(
        azimuth_deg   = syn_44.azimuth_deg,
        elevation_deg = syn_44.elevation_deg,
        ir            = syn_44.ir,
        sample_rate   = float(TARGET_FS_HZ),
        licence_code  = LICENCE_SYNTHETIC,
        title         = "44.1 kHz taps mislabelled as 48 kHz",
        symmetric_src = True,
    )
    lie_metrics = audit_dataset_48k(header_lie, src_raw = syn_44, verbose = False)
    lie_err_us  = abs(lie_metrics.itd_az90_us - metrics.itd_az90_us)
    if lie_err_us <= 50.0:
        print(
            f"self-test FAILED: 44.1->48 kHz header-lie control shifted 90-deg ITD by "
            f"{lie_err_us:.2f} us (expected > 50.0 us)"
        )
        return 1

    ir_zoh_48  = resample_ir_zoh(syn_44.ir[:36], syn_44.sample_rate, float(TARGET_FS_HZ), 140)
    zoh_err_db = highband_zoh_ripple_db(ir_zoh_48, ir_48[:36], float(TARGET_FS_HZ))
    if zoh_err_db <= 0.50:
        print(f"self-test FAILED: ZOH 4..8 kHz ripple {zoh_err_db:.3f} dB <= 0.50 dB")
        return 1

    tampered = bytearray(enc.value)
    tampered[6] = LICENCE_FLAGGED_CIPIC
    if decode_cavhrtf_bytes(bytes(tampered)).is_ok():
        print("self-test FAILED: flagged CIPIC tag in .cavhrtf header was not refused")
        return 1

    huge_scale = bytearray(enc.value)
    struct.pack_into("<d", huge_scale, 22, 1.0e200)
    if decode_cavhrtf_bytes(bytes(huge_scale)).is_ok():
        print("self-test FAILED: crafted tap_scale=1e200 .cavhrtf was not refused")
        return 1

    dup_az = np.array([0.0, 0.0], dtype = np.float64)
    dup_el = np.array([0.0, 0.0], dtype = np.float64)
    if encode_cavhrtf_bytes(dup_az, dup_el, ir_48[:2], LICENCE_SYNTHETIC, "dup").is_ok():
        print("self-test FAILED: duplicate directions were not refused")
        return 1

    print(
        f"hrtf_convert self-test: ok (48k ITD drift={metrics.resample_itd_rms_us:.2f} us, "
        f"ILD drift={metrics.resample_ild_rms_db:.3f} dB, "
        f"header-lie err={lie_err_us:.1f} us > 50 us, "
        f"ZOH ripple={zoh_err_db:.2f} dB > 0.5 dB, "
        f"SH o3={metrics.e5_order3_itd_rms_us:.1f} us vs o1={metrics.e5_order1_itd_rms_us:.1f} us)"
    )
    return 0


# ========================================== CLI ===========================================

def main(argv: Sequence[str]) -> int:
    """
    Command-line entry point for ``scripts/hrtf_convert.py``.

    Args:
        argv (Sequence[str]): Command-line arguments after the script path.
    Returns:
        int: 0 on success, 1 on refusal or argument error.
    """
    if not argv or "-h" in argv or "--help" in argv:
        print((__doc__ or "").strip())
        return 0
    if "--self-test" in argv:
        return self_test()

    input_str:   str | None = None
    out_str:     str | None = None
    licence_str: str        = "auto"
    storage_str: str        = "i16"
    grid_str:    str        = "full"
    taps_opt:    int | None = None
    symmetric:   bool       = False
    do_audit:    bool       = False

    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--out" and idx + 1 < len(argv):
            out_str = argv[idx + 1]
            idx += 2
        elif arg == "--licence" and idx + 1 < len(argv):
            licence_str = argv[idx + 1]
            idx += 2
        elif arg == "--storage" and idx + 1 < len(argv):
            storage_str = argv[idx + 1]
            idx += 2
        elif arg == "--grid" and idx + 1 < len(argv):
            grid_str = argv[idx + 1]
            idx += 2
        elif arg == "--taps" and idx + 1 < len(argv):
            taps_opt = int(argv[idx + 1])
            idx += 2
        elif arg == "--symmetric":
            symmetric = True
            idx += 1
        elif arg == "--audit":
            do_audit = True
            idx += 1
        elif not arg.startswith("-") and input_str is None:
            input_str = arg
            idx += 1
        else:
            print(f"hrtf_convert: unrecognised or incomplete option `{arg}`", file = sys.stderr)
            return 1

    if input_str is None or out_str is None:
        print("hrtf_convert: expected <input> and --out <output.cavhrtf>", file = sys.stderr)
        return 1
    if storage_str not in ("i16", "f32"):
        print(f"hrtf_convert: --storage must be i16 or f32, got `{storage_str}`", file = sys.stderr)
        return 1
    if grid_str not in ("full", "compact710"):
        print(f"hrtf_convert: --grid must be full or compact710, got `{grid_str}`", file = sys.stderr)
        return 1

    storage_code = STORAGE_I16 if storage_str == "i16" else STORAGE_F32
    conv = convert_hrtf(
        input_path  = Path(input_str),
        requested   = licence_str,
        storage     = storage_code,
        grid        = grid_str,
        target_taps = taps_opt,
        symmetric   = symmetric,
    )
    if not isinstance(conv, Ok):
        err = conv.error
        print(f"hrtf_convert refused [{err.code}]: {err}", file = sys.stderr)
        return 1

    blob, ds_48k, src_raw = conv.value
    out_path = Path(out_str)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_bytes(blob)
    sha256 = hashlib.sha256(blob).hexdigest()
    print(
        f"wrote {out_path} ({len(blob)} bytes, sha256={sha256[:16]}..., "
        f"dirs={ds_48k.ir.shape[0]}, taps={ds_48k.ir.shape[2]}, fs={TARGET_FS_HZ} Hz)"
    )
    if do_audit:
        audit_m  = audit_dataset_48k(ds_48k, src_raw = src_raw, verbose = True)
        failures = verify_audit_gates(audit_m, src_raw = src_raw, check_ild_magnitude = True)
        if failures:
            print("48k audit FAILED gates:\n  " + "\n  ".join(failures), file = sys.stderr)
            return 1
        print("48k audit: all pre-registered RESAMPLE-48K gates and controls passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
