"""tagCustom48h12 (the family in mbot_vision) images and detection through the AprilTag C library, the one apriltag_ros uses."""
import ctypes as C
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

FAMILY = "tagCustom48h12"
BORDER, TOTAL = 6, 10          # black square and full printed width, in modules


class _Img(C.Structure): _fields_ = [("width", C.c_int32), ("height", C.c_int32), ("stride", C.c_int32), ("buf", C.POINTER(C.c_uint8))]


@lru_cache
def _lib():
    L = C.CDLL(str(Path(os.environ["CONDA_PREFIX"]) / "lib/libapriltag.so"))
    f = getattr(L, FAMILY + "_create"); f.restype = C.c_void_p
    L.apriltag_to_image.restype = C.POINTER(_Img); L.apriltag_to_image.argtypes = [C.c_void_p, C.c_uint32]
    return L, f()


@lru_cache
def image(tag_id):
    """TOTAL x TOTAL uint8 modules, as printed (row 0 = top)."""
    L, fam = _lib(); im = L.apriltag_to_image(fam, tag_id).contents
    a = np.ctypeslib.as_array(im.buf, (im.height, im.stride))[:, :im.width].copy()
    assert a.shape == (TOTAL, TOTAL), a.shape
    return a


@lru_cache
def _detector(decimate):
    import apriltag
    return apriltag.apriltag(FAMILY, threads=1, maxhamming=0, decimate=decimate, blur=0.0, refine_edges=True)


def detect(gray, K, size=0.054, decimate=4.0):
    """[(id, R, t, corners)], tag pose in the camera optical frame (x right, y down, z forward). Same settings as mbot_vision.
    Tag axes: x right, y down as printed, z into the tag."""
    import cv2
    out = []
    for d in _detector(decimate).detect(np.ascontiguousarray(gray)):
        c = np.array(d["lb-rb-rt-lt"], float); h = size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        n, rv, tv, err = cv2.solvePnPGeneric(obj, c, K, None, flags=cv2.SOLVEPNP_IPPE)
        if n: out.append((d["id"], cv2.Rodrigues(rv[0])[0], tv[0].ravel(), c))
    return out
