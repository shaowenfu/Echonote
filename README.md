# EchoNote

说出来，就记下来。

EchoNote 是一个 Windows 常驻小程序：只要它开着，就一直听麦克风。你想到一句话，直接说出来，停顿一下，这句话就带着时间写进当天的笔记里。不用按键，不用唤醒词。

- **全程本地**：语音检测和识别都在你自己的电脑上完成，录音不上传、默认也不保存。
- **纯文本笔记**：每天一个 Markdown 文件，放在 `文档\EchoNote\`，形如：

  ```markdown
  # 2026-12-12

  - 14:03:27 明天上午十点记得给客户回电话。
  - 14:10:02 这个想法可以用在下一个版本里。
  ```

## 安装

**方式一：下载打包好的程序。** 在本仓库 GitHub 页面的 Actions → 最近一次成功的 `build` → Artifacts 里下载 `EchoNote-windows`，解压后运行 `EchoNote.exe`。

**方式二：用 Python 运行**（需要 Python 3.11 或更高）：

```
pip install .
pythonw -m echonote
```

第一次启动会下载识别模型（默认 `small`，约 500 MB），窗口上会显示"正在加载识别模型"。下载完成后即可离线使用。

## 使用

- 启动后右下角托盘出现一个麦克风图标，颜色表示状态：
  **绿**＝正在听，**红**＝听到你在说话，**灰**＝已暂停，**蓝**＝正在加载模型，**黄**＝麦克风打不开。
- 说完一句话后停顿约 1 秒，这句话就会出现在窗口里并写入文件。
- 关闭窗口不会退出，程序继续在托盘里听。右键托盘图标可以：暂停监听、打开今天的笔记、打开笔记文件夹、打开配置文件、设置开机自动启动、退出。
- **暂停时麦克风会被真正关闭**（Windows 的"麦克风使用中"标志会消失）。

## 配置

配置文件在 `%APPDATA%\EchoNote\config.toml`（托盘菜单里可以直接打开），第一次运行时自动生成并带有说明。改完后重启生效。

| 配置项 | 默认 | 说明 |
|---|---|---|
| `language` | `"zh"` | 识别语言，或 `"auto"` 自动判断 |
| `model` | `"small"` | `tiny` / `base` / `small` / `medium` / `large-v3`，越大越准越慢 |
| `device` | `"auto"` | 有 NVIDIA 显卡时自动用 GPU，否则用 CPU |
| `initial_prompt` | 一句中文提示 | 引导输出简体中文和标点 |
| `notes_dir` | 空 | 笔记文件夹，空 = `文档\EchoNote` |
| `wake_word` | 空 | 填了（如 `"记一下"`）就只记以它开头的句子 |
| `save_audio` | `false` | 是否同时把每段录音存成 wav |
| `vad_threshold` | `0.5` | 语音检测灵敏度，调大可减少误触发 |
| `silence_ms` | `800` | 停顿多久算一句话结束 |
| `min_speech_ms` | `400` | 短于这个时长的声音忽略 |
| `input_device` | 空 | 麦克风，空 = 系统默认 |

## 需要知道的事

- 它会记下麦克风听到的**所有**说话声，包括旁人、视频和电话里的声音。不想被记录时请暂停；或者设置 `wake_word`，只记以口令开头的句子。
- `wake_word` 是在识别出文字之后按开头过滤，不是低功耗的唤醒词检测，所以不会更省电。
- 识别模型常驻内存（`small` 约占 500 MB–1 GB）。没人说话时只有语音检测在运行，CPU 占用很低；说话后识别一句通常需要 1–3 秒（CPU）。
- 口音重、环境吵或说得很短时会识别错。嫌不准可以换 `medium`，嫌慢可以换 `base`。
- 使用 GPU 需要另外安装 CUDA 12 和 cuDNN 9 的运行库；没有的话会自动退回 CPU。

## 开发

```
pip install -e ".[dev,build]"
pytest                                    # 单元测试
python -m echonote --wav some.wav         # 不用麦克风，识别一个 16 kHz 单声道 wav
pyinstaller --noconfirm echonote.spec     # 在 Windows 上打包到 dist\EchoNote\
```

结构：`audio.py`（麦克风）→ `vad.py`（Silero VAD）→ `segmenter.py`（切句）→ `transcriber.py`（faster-whisper）→ `notes.py`（写文件），由 `engine.py` 串起来；`tray.py` 和 `window.py` 是界面。

语音检测模型 `echonote/assets/silero_vad.onnx` 来自 [Silero VAD](https://github.com/snakers4/silero-vad)（MIT 许可）。
