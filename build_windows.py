"""在安装有 NumPy、Pillow、opencv-python-headless 与 PyInstaller 的 Windows Python 环境里构建独立版。"""
from src import app_info as product
from pathlib import Path
import sys
import subprocess
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    source=here/'src'
    version_file=here/'build'/'version.txt'
    version_file.parent.mkdir(exist_ok=True)
    version_file.write_text(product.windows_version(),encoding='utf-8')
    subprocess.run([sys.executable,'-m','PyInstaller','--onefile','--windowed','--noupx','--name',product.FILE_STEM,
        *[arg for file in ('LICENSE','ThirdPartyNotices.txt','OpenCV-LICENSE.txt','OpenCV-LICENSE-3RD-PARTY.txt')
          for arg in ('--add-data',str(here/file)+';.')],
        '--paths',str(source),'--add-data',str(source/'strokes.npz')+';.','--add-data',str(source/'app.ico')+';.',
        '--add-data',str(source/'context.npz')+';.',
        '--add-data',str(source/'texture.npz')+';.','--add-data',str(source/'residual.npz')+';.','--add-data',str(source/'ranker.npz')+';.','--add-data',str(source/'review.npz')+';.','--icon',str(source/'app.ico'),'--version-file',str(version_file),
        '--exclude-module','pytest','--exclude-module','matplotlib','--exclude-module','IPython',
        '--exclude-module','scipy','--exclude-module','pandas',str(source/'EroMangaDecensor.py')],cwd=here,check=True)
