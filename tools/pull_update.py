"""Pull the configured upstream; also record successful already-up-to-date pulls."""
import subprocess
import sys
import uuid
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from core.git_activity import git_activity

def head():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=root).strip()

if __name__=='__main__':
    before=head()
    subprocess.run(['git','pull','--ff-only'],cwd=root,check=True)
    extra=uuid.uuid4().hex if head()==before else None
    print('Git 同步累计',git_activity(root,root/'data',extra_event=extra),'次')
