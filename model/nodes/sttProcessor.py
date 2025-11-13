# sttProcessor.py
from model.state import AgentState
import torch

# Prefer Whisper classes for STT
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# audio loading helpers
def load_audio_file(path: str, target_sr: int = 16000):
    """
    Try torchaudio first, otherwise use librosa. Returns a 1D float32 numpy array and sample rate.
    """
    try:
        import torchaudio
        waveform, sr = torchaudio.load(path)  # waveform: (channels, samples)
        waveform = waveform.mean(dim=0).cpu().numpy()  # to mono
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(torch.from_numpy(waveform)).numpy()
            sr = target_sr
        return waveform.astype("float32"), sr
    except Exception:
        # fallback to librosa + soundfile
        import soundfile as sf
        import librosa
        audio, sr = sf.read(path)           # preserves multi-channel if present
        if audio.ndim > 1:
            audio = audio.mean(axis=1)     # to mono
        if sr != target_sr:
            audio = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return audio.astype("float32"), sr

def parse_audio(file: str, model_id: str = "openai/whisper-small") -> str:
    """
    Transcribe `file` with a Whisper model. Returns a single string.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load processor + model
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    model.eval()

    # load audio
    audio, sr = load_audio_file(file, target_sr=16000)

    # prepare inputs - Whisper expects "input_features"
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    input_features = inputs.input_features.to(device)

    # generate (greedy by default). You can pass decoding options if needed.
    with torch.no_grad():
        predicted_ids = model.generate(input_features, max_new_tokens=500)

    # decode to text
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)
    # `batch_decode` returns a list; we transcribed one audio file, so take [0]
    transcript_text = transcription[0] if isinstance(transcription, (list, tuple)) else str(transcription)

    print("Transcription:", transcript_text)
    return transcript_text

def stt_processor_node(state: AgentState) -> AgentState:
    """
    Node: transcribe audio at state['file'] and set state['user_input'].
    """
    state['input_mode'] = 'audio'
    file_path = state.get('file')
    if not file_path:
        state['user_input'] = ""
        return state

    # choose a model id (can be "openai/whisper-small", "openai/whisper-medium", "openai/whisper-large-v2", etc.)
    state['user_input'] = parse_audio(file_path, model_id="openai/whisper-small")
    return state
