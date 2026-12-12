# PyInstaller build: pyinstaller echonote.spec  ->  dist/EchoNote/EchoNote.exe
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [
    ("echonote/assets/silero_vad.onnx", "echonote/assets"),
    ("echonote/assets/SILERO_VAD_LICENSE", "echonote/assets"),
]
datas += collect_data_files("faster_whisper")
binaries = collect_dynamic_libs("ctranslate2") + collect_dynamic_libs("onnxruntime")

a = Analysis(
    ["run_echonote.py"],
    datas=datas,
    binaries=binaries,
    hiddenimports=["pystray._win32"],
    excludes=["torch", "matplotlib", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="EchoNote",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="EchoNote")
