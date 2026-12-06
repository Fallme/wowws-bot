"""Count observed Git acquisitions for this checkout; polling is idempotent."""
import hashlib
import sqlite3
import subprocess
from pathlib import Path

def git_activity(repo: Path, data_dir: Path, *, extra_event=None):
    data_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(data_dir/'git_activity.sqlite3', timeout=5) as db:
        db.execute('CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY)')
        # The raw reflog includes both object names and timestamps, so repeated
        # checks do not count an old operation again, even after a restart.
        cmd=['git','-C',str(repo),'rev-parse','--path-format=absolute','--git-path','logs/HEAD']
        try:
            path=Path(subprocess.check_output(cmd,text=True,stderr=subprocess.DEVNULL,timeout=3).strip())
            with path.open('rb') as log:
                for row in log:
                    message=row.partition(b'\t')[2]
                    if message.startswith((b'clone: from ', b'pull:', b'pull ')):
                        key=hashlib.sha256(row).hexdigest()
                        db.execute('INSERT OR IGNORE INTO events VALUES (?)',(key,))
        except (OSError,subprocess.SubprocessError):
            pass
        if extra_event:
            db.execute('INSERT OR IGNORE INTO events VALUES (?)',(extra_event,))
        return db.execute('SELECT count(*) FROM events').fetchone()[0]
