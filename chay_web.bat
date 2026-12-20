@echo off
cd /d "%~dp0"
if not exist .venv\da_cai_xong.txt (
  echo Lan dau chay: dang tao moi truong va cai thu vien, can Internet, mat vai phut...
  python -m venv .venv || goto loi
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto loi
  echo ok> .venv\da_cai_xong.txt
)
echo Dang khoi dong, doi khoang 10 giay. Trinh duyet se tu mo.
echo Nhan Ctrl + C hoac dong cua so nay de tat web.
.venv\Scripts\python.exe server.py --open
goto :eof
:loi
echo.
echo Cai dat khong thanh cong. Kiem tra da cai Python 3.10 tro len va co Internet, roi chay lai.
rmdir /s /q .venv 2>nul
pause
