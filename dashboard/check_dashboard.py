from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.train import check_files
import tempfile
check_files()
with tempfile.TemporaryFile(dir=Path('runs')) as f:
    f.write(b'write check')
app=AppTest.from_file('app.py',default_timeout=180).run()
for page in app.sidebar.radio[0].options:
    app.sidebar.radio[0].set_value(page).run()
    if app.exception or app.error:
        raise RuntimeError((page, app.exception, app.error))
    print('Passed',page)
