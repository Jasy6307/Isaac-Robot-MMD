"""Find an FFmpeg executable for G1 and PMX media tools."""

import os
from pathlib import Path
import shutil


def find_ffmpeg(explicit=None, *, required=True):
    """Prefer an explicit binary, PATH, the current Python, then local Windows installs."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return str(path)
        executable = shutil.which(os.fspath(explicit))
        if executable:
            return executable
        raise FileNotFoundError(path)

    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        pass

    home_roaming = Path.home() / "AppData" / "Roaming"
    appdata = Path(os.environ.get("APPDATA") or home_roaming)
    for folder in dict.fromkeys((appdata, home_roaming)):
        pattern = "Python/Python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*.exe"
        executable = max((path for path in folder.glob(pattern) if path.is_file()), default=None)
        if executable is not None:
            return str(executable)
    if required:
        raise RuntimeError("FFmpeg is required; install imageio-ffmpeg or pass --ffmpeg PATH")
    return None
