"""Optional SpeexDSP acoustic echo canceller. One state per listening session."""

import ctypes as ct
import sys
from pathlib import Path


class AdaptiveEcho:
    def __init__(self, library: Path) -> None:
        lib = ct.CDLL(str(library))
        self.lib = lib
        ptr = ct.c_void_p
        lib.speex_echo_state_init.argtypes = [ct.c_int, ct.c_int]
        lib.speex_echo_state_init.restype = ptr
        lib.speex_echo_state_destroy.argtypes = [ptr]
        lib.speex_echo_ctl.argtypes = [ptr, ct.c_int, ptr]
        lib.speex_echo_cancellation.argtypes = [ptr, ptr, ptr, ptr]
        lib.speex_echo_cancellation.restype = None
        lib.speex_preprocess_state_init.argtypes = [ct.c_int, ct.c_int]
        lib.speex_preprocess_state_init.restype = ptr
        lib.speex_preprocess_ctl.argtypes = [ptr, ct.c_int, ptr]
        lib.speex_preprocess_run.argtypes = [ptr, ptr]
        lib.speex_preprocess_state_destroy.argtypes = [ptr]
        self.state = lib.speex_echo_state_init(256, 4096)
        if not self.state:
            raise MemoryError
        if lib.speex_echo_ctl(self.state, 24, ct.byref(ct.c_int(16000))) != 0:
            raise OSError("SpeexDSP sampling rate unsupported")

        self.post = lib.speex_preprocess_state_init(256, 16000)
        if not self.post:
            raise MemoryError
        lib.speex_preprocess_ctl(self.post, 24, self.state)  # SPEEX_PREPROCESS_SET_ECHO_STATE
        for option, db in [(18, -10), (20, -50), (22, -12)]:
            lib.speex_preprocess_ctl(self.post, option, ct.byref(ct.c_int(db)))

    def __del__(self) -> None:
        if getattr(self, "post", None):
            self.lib.speex_preprocess_state_destroy(self.post)
        if getattr(self, "state", None):
            self.lib.speex_echo_state_destroy(self.state)

    def clean(self, mic: bytes, ref: bytes) -> bytes:
        if len(mic) != 1024 or len(ref) != 1024:
            raise ValueError("Expected a pair of 32 ms frames")
        out = ct.create_string_buffer(1024)
        for pos in (0, 512):
            self.lib.speex_echo_cancellation(self.state, mic[pos:], ref[pos:], ct.byref(out, pos))
            self.lib.speex_preprocess_run(self.post, ct.byref(out, pos))
        return out.raw


def load_echo() -> AdaptiveEcho | None:
    try:
        return AdaptiveEcho(Path(sys.prefix) / "lib" / "libspeexdsp.1.dylib")
    except (OSError, AttributeError):
        return None
