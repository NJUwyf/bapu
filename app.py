"""
Streamlit UI for Basic Pitch MIDI transcription.
Chinese interface, with page navigation in sidebar.
Only two user-adjustable thresholds.
"""

import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import torch
import librosa

from infer import (
    run_model_chunked,
    posteriorgram_to_notes,
    events_to_midi,
    SAMPLE_RATE,
    HOP_LENGTH,
)
from model import BasicPitch

st.set_page_config(page_title="音频转MIDI", layout="wide")

page_options = ["音频转MIDI", "模型细节"]
if "page" in st.query_params:
    try:
        default_idx = page_options.index(st.query_params["page"])
    except ValueError:
        default_idx = 0
else:
    default_idx = 0
selected_page = st.sidebar.radio(
    "选择页面",
    page_options,
    index=default_idx,
    label_visibility="collapsed"
)
if selected_page != st.query_params.get("page"):
    st.query_params["page"] = selected_page


st.markdown("""
<style>
    .main > div {
        border-radius: 16px;
    }
    .stButton > button {
        border-radius: 40px;
        padding: 0.5rem 2rem;
        font-weight: 500;
        transition: all 0.2s ease;
        border: none;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(75,123,236,0.2);
    }
    .stFileUploader > div {
        border: 1px dashed #cbd5e1;
        border-radius: 20px;
        background-color: #ffffff;
        padding: 1rem;
    }
    .css-1d391kg, .css-1633bj2 {
        background-color: #ffffff;
        border-right: 1px solid #eef2f6;
    }
    .stAlert, .stInfo, .stSuccess, .stError {
        border-radius: 12px;
        border-left-width: 4px;
    }
    .stSlider > div {
        border-radius: 8px;
    }
    .stDownloadButton > button {
        background-color: #10b981;
        color: white;
    }
    .stDownloadButton > button:hover {
        background-color: #059669;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* ========== 侧边栏美化 ========== */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #eef2f6;
        box-shadow: 2px 0 8px rgba(0,0,0,0.02);
    }
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stRadio label {
        font-weight: 600;
        font-size: 1.05rem;
    }
    [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        gap: 0.4rem;
        margin-top: 0.5rem;
    }
    [data-testid="stSidebar"] .stRadio [role="radio"] {
        padding: 0.6rem 1rem;
        border-radius: 14px;
        background-color: #f8fafc;
        margin: 0.2rem 0;
        transition: all 0.2s ease;
        font-weight: 500;
        font-size: 1rem;
        border: 1px solid transparent;
    }
    [data-testid="stSidebar"] .stRadio [role="radio"]:hover {
        background-color: #eef2ff;
        border-color: #cbd5e1;
        transform: translateX(2px);
    }
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] {
        background-color: #4B7BEC;
        color: white;
        font-weight: 600;
        border-color: #4B7BEC;
        box-shadow: 0 2px 6px rgba(75,123,236,0.2);
    }
    /* 侧边栏标题样式 */
    [data-testid="stSidebar"] .st-emotion-cache-1v3ma8h h1,
    [data-testid="stSidebar"] .st-emotion-cache-1v3ma8h h2,
    [data-testid="stSidebar"] .st-emotion-cache-1v3ma8h h3 {
        font-weight: 700;
        letter-spacing: -0.3px;
    }
</style>
""", unsafe_allow_html=True)

MIN_NOTE_FRAMES = 6                    
INFER_ONSET_FROM_FRAME = True           
MAX_VELOCITY = 127                      
FIXED_VELOCITY = 80                     
USE_NOTE_PROB_FOR_VELOCITY = True       
CHUNK_SECONDS = 20.0                    
OVERLAP_SECONDS = 1.0                   


@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BasicPitch().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model, device


if selected_page == "音频转MIDI":
    st.title("音频转midi v0")
    st.markdown("类似Spotify实验室的Basic-pitch模型，更改网络结构后重新训练，并做了一些其他的调整（详见[“模型细节”](?page=模型细节)）")
    st.markdown("上传音频文件（MP3、WAV、FLAC），将其转换为MIDI文件。最长支持10分钟。")
    st.markdown("#### 若您觉得出来的文件声音过于嘈杂，可尝试调大这两个参数。一般情况下0.6和0.3是最佳值")
    # 两个调节参数放在主页面，并排显示
    col1, col2 = st.columns(2)
    with col1:
        onset_threshold = st.slider(
            "起始检测阈值，推荐0.6", 0.5, 0.99, 0.6, 0.01,
            help="音符开始所需的最小起始概率"
        )
    with col2:
        frame_threshold = st.slider(
            "持续帧阈值，推荐0.3", 0.2, 0.5, 0.3, 0.01,
            help="维持音符所需的最小帧概率（同时用于力度映射）"
        )


    note_velocity_threshold = frame_threshold

    MAX_DURATION_SEC = 600

    uploaded_file = st.file_uploader(
        "选择音频文件",
        type=["mp3", "wav", "flac"],
        help="支持 MP3, WAV, FLAC，时长不超过10分钟"
    )

    if uploaded_file is not None:

        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_audio:
            tmp_audio.write(uploaded_file.read())
            tmp_audio_path = tmp_audio.name


        duration = None
        try:
            duration = librosa.get_duration(filename=tmp_audio_path)
        except Exception:
            try:

                y_small, _ = librosa.load(tmp_audio_path, sr=SAMPLE_RATE, mono=True, duration=0.1)
                if len(y_small) > 0:
                    duration = librosa.get_duration(filename=tmp_audio_path)
            except Exception:
                pass

        if duration is None:
            st.error("无法获取音频时长，请尝试其他文件")
            Path(tmp_audio_path).unlink(missing_ok=True)
            st.stop()

        if duration > MAX_DURATION_SEC:
            st.error(f"音频时长为 {duration:.1f} 秒，超过最大允许的 {MAX_DURATION_SEC} 秒（10分钟），请上传较短的音频")
            Path(tmp_audio_path).unlink(missing_ok=True)
            st.stop()

        st.info(f"音频时长: {duration:.2f} 秒（符合限制）")

        if st.button("开始转换", type="primary"):
            try:
                model_path = "final_v0.pt"
                model, device = load_model(model_path)
                st.write(f"模型已加载，设备: {device}")

                # 加载完整音频
                with st.spinner("加载音频中..."):
                    y, _ = librosa.load(tmp_audio_path, sr=SAMPLE_RATE, mono=True)

                # 计算HCQT
                with st.spinner("计算HCQT（长音频可能需要一些时间）..."):
                    from dataset import compute_hcqt
                    hcqt = compute_hcqt(y, SAMPLE_RATE)

                # 分块推理
                chunk_frames = int(round(CHUNK_SECONDS * SAMPLE_RATE / HOP_LENGTH))
                overlap_frames = int(round(OVERLAP_SECONDS * SAMPLE_RATE / HOP_LENGTH))
                st.write(f"分块处理: 每块 {chunk_frames} 帧，重叠 {overlap_frames} 帧")
                with st.spinner("模型推理中（分块处理）..."):
                    onset, note, contour = run_model_chunked(
                        model, hcqt, device, chunk_frames, overlap_frames
                    )

                # 后处理
                with st.spinner("解码音符中..."):
                    events = posteriorgram_to_notes(
                        onset, note,
                        onset_thr=onset_threshold,
                        frame_thr=frame_threshold,
                        min_frames=MIN_NOTE_FRAMES,
                        infer_onset_from_frame=INFER_ONSET_FROM_FRAME,
                    )
                st.write(f"检测到 {len(events)} 个音符")

                # 生成MIDI（力度阈值自动等于 frame_threshold）
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp_midi:
                    events_to_midi(
                        events,
                        tmp_midi.name,
                        note_velocity_threshold=note_velocity_threshold,
                        max_velocity=MAX_VELOCITY,
                        fixed_velocity=FIXED_VELOCITY,
                        use_note_prob_for_velocity=USE_NOTE_PROB_FOR_VELOCITY,
                    )
                    midi_path = tmp_midi.name

                with open(midi_path, "rb") as f:
                    midi_data = f.read()
                st.download_button(
                    label="下载MIDI文件",
                    data=midi_data,
                    file_name="transcription.mid",
                    mime="audio/midi",
                )

                # 可选统计
                with st.expander("显示后验概率统计"):
                    st.write(f"起始概率范围: [{onset.min():.3f}, {onset.max():.3f}]")
                    st.write(f"音符概率范围: [{note.min():.3f}, {note.max():.3f}]")
                    st.write(f"轮廓概率范围: [{contour.min():.3f}, {contour.max():.3f}]")

                # MIDI 使用指南（独立字符串，正常渲染）
                midi_guide = """
### MIDI 文件使用指南

MIDI 文件不包含音频，只记录音符、节奏等演奏数据，体积小、编辑灵活。

#### Windows
- **直接播放**：双击文件，使用系统自带的 Windows Media Player 即可播放。
- **编辑/编曲**：拖入 FL Studio、Cakewalk (免费)、Reaper 等 DAW 软件。

#### Apple (macOS / iOS)
- **macOS**：用 GarageBand（库乐队）打开，直接将 .mid 文件拖入软件乐器轨道。  
官方教程：[在 Mac 上的库乐队中导入音频和 MIDI 文件](https://support.apple.com/zh-cn/guide/garageband/gbndd01649ed/)
- **iOS/iPadOS**：用 GarageBand 打开。将 MIDI 文件保存到“文件”App，在库乐队的“乐段浏览器”中从“文件”标签导入。  
官方教程：[将音频和 MIDI 文件导入到 iPhone/iPad 版库乐队](https://support.apple.com/zh-cn/guide/garageband-iphone/chsab9d208e/)

#### Android
- 安装 **MIDI Voyager**、**MIDI Clef** 或 **完美钢琴 (Perfect Piano)**，打开后选择本地 MIDI 文件即可。

#### Linux / 其他平台
- **Linux**：推荐 Drumstick MIDI File Player 或 MuseScore。
- **网页/通用**：搜索“在线 MIDI 播放器”，直接将文件拖入浏览器即可播放。
- **HarmonyOS/Chrome OS**：可安装上述 Android 应用，或使用网页版工具。

#### 提示
- 播放效果取决于系统音源，可下载 SoundFont（如 FluidR3 GM）提升音质。
- 手机播放音质一般不如电脑，用 DAW 软件可获得更好的编辑体验。
"""
                st.markdown(midi_guide, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"转换失败: {e}")
            finally:
                Path(tmp_audio_path).unlink(missing_ok=True)

        # 预览音频
        with st.expander("预览上传的音频"):
            st.audio(uploaded_file, format="audio/wav")


elif selected_page == "模型细节":
    with open('detail.md', 'r', encoding='utf-8') as f:
        content = f.read()
        st.markdown(content,unsafe_allow_html=True)