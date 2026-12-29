"""Publish an offline, self-contained U4.4 dashboard from the append-only event log."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time


TEMPLATE = Path(__file__).with_suffix('.html')
MARKER = '/*EVENT_SNAPSHOT*/'


def _finite(token):
    value = float(token)
    return value if math.isfinite(value) else None


def snapshot(root: Path):
    events = []
    skipped = []
    source = root / 'events.jsonl'
    if source.is_file():
        # An incomplete final write must not obscure the completed earlier events.
        with source.open('rb') as stream:
            for index, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line.decode('utf-8-sig'), parse_constant=lambda _: None,
                                      parse_float=_finite)
                    if not isinstance(data, dict) or not isinstance(data.get('kind'), str):
                        raise ValueError('Expected an event object with kind')
                    events.append(data)
                except (ValueError, UnicodeError):
                    skipped.append(index)
    return dict(events=events, skipped=skipped, generated=time.time())


def render(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    # The browser must treat every event value as data, including a literal closing script tag.
    safe = raw.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(MARKER) != 1:
        raise ValueError('Expected exactly one U4.4 snapshot marker')
    return template.replace(MARKER, safe)


def publish(root: Path) -> Path:
    """Called by the experiment after appending events. No server or timer is required."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    page = render(snapshot(root))
    output = root / 'dashboard.html'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', errors='backslashreplace',
                                     dir=root, prefix='.dash44-', suffix='.tmp',
                                     delete=False) as f:
        pending = Path(f.name)
        try:
            f.write(page)
        except BaseException:
            f.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(5):
            try:
                os.replace(pending, output)
                break
            except PermissionError:
                # A Windows browser may have the previous page open during a reload.
                if attempt == 4:
                    raise
                time.sleep(.025 * (attempt + 1))
    finally:
        pending.unlink(missing_ok=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing events.jsonl')
    print(publish(parser.parse_args().root))
