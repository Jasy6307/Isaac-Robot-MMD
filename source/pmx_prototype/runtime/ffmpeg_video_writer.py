"""Write RGB24 frames to FFmpeg and publish the completed video."""

from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


class FFmpegVideoWriter:
    def __init__(self, ffmpeg, output, log_path, *, size, fps, frames, audio=None,
                 audio_filter='volume=0.25,apad', log_options=('-hide_banner',),
                 threads=None, output_suffix=None):
        output = Path(output)
        self._output = output.resolve()
        self._log_path = Path(log_path)
        width, height = size
        self._shape = (height, width, 3)
        command = [str(ffmpeg), '-y', *log_options, '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0']
        if audio is not None:
            command += ['-i', str(Path(audio).resolve()), '-map', '0:v:0', '-map', '1:a:0',
                        '-c:a', 'aac', '-b:a', '192k', '-af', audio_filter]
        command += ['-c:v', 'libx264', '-crf', '18', '-preset', 'fast']
        if threads is not None:
            command += ['-threads', str(threads)]
        command += ['-pix_fmt', 'yuv420p', '-t', str(frames / fps), '-movflags', '+faststart']

        with NamedTemporaryFile(dir=self._output.parent, prefix='.pmx-',
                                suffix='.partial' + (output_suffix or output.suffix),
                                delete=False) as temporary:
            self._temporary = Path(temporary.name)
        try:
            with self._log_path.open('wb') as log:
                self._process = subprocess.Popen([*command, str(self._temporary)],
                                                 stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        except BaseException:
            self._temporary.unlink(missing_ok=True)
            raise

    def write(self, rgb):
        if rgb.shape != self._shape or rgb.dtype != 'uint8':
            raise ValueError(f'Expected RGB24 frame {self._shape}, got {rgb.shape} {rgb.dtype}')
        try:
            self._process.stdin.write(rgb.tobytes())
        except OSError as error:
            raise RuntimeError(f'Writing to FFmpeg failed. See {self._log_path}') from error

    def finish(self):
        try:
            self._process.stdin.close()
        except OSError as error:
            raise RuntimeError(f'Closing FFmpeg input failed. See {self._log_path}') from error
        code = self._process.wait()
        if code:
            raise RuntimeError(f'FFmpeg exited with code {code}. See {self._log_path}')
        self._temporary.replace(self._output)
        self._temporary = None

    def close(self):
        """Reap FFmpeg and discard any unpublished video."""
        try:
            if self._process.poll() is None:
                self._process.kill()
            self._process.wait()
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                # A stopped process cannot receive any remaining buffered frames.
                pass
            if self._temporary is not None:
                self._temporary.unlink(missing_ok=True)
