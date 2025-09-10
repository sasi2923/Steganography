"""
Streamlit app demonstrating:
1) Image Steganography (LSB method)
2) Audio Steganography (WAV PCM LSB)

Run:
pip install streamlit pillow numpy
streamlit run steganography_streamlit_app.py

Notes:
- Image LSB works best with lossless images (PNG). JPEG is lossy and will corrupt hidden data if re-saved as JPEG after embedding. Use PNG for reliable results.
- Audio stego supports WAV PCM (16-bit); compressed audio (mp3) is not supported here.
"""

import streamlit as st
from PIL import Image
import numpy as np
import io
import wave
import struct

st.set_page_config(page_title="Steganography Demo (Image + Audio)", layout="wide")
st.title("Image and Audio Steganography")

# --------------------------- Utility functions: Image LSB ---------------------------

def _text_to_bits(text: bytes) -> list:
    bits = []
    for b in text:
        for i in range(8):
            bits.append((b >> (7 - i)) & 1)
    return bits


def _bits_to_bytes(bits: list) -> bytes:
    b = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            if i + j < len(bits):
                byte = (byte << 1) | bits[i + j]
            else:
                byte = (byte << 1)
        b.append(byte)
    return bytes(b)


def image_capacity(img: Image.Image) -> int:
    w, h = img.size
    mode = img.mode
    channels = len(img.getbands())
    return w * h * channels


def encode_image_lsb(img: Image.Image, secret: bytes) -> Image.Image:
    sentinel = b"<<<END>>>"
    data = secret + sentinel
    bits = _text_to_bits(data)

    cap = image_capacity(img)
    if len(bits) > cap:
        raise ValueError(f"Message too large for image capacity ({len(bits)} bits needed, {cap} available)")

    arr = np.array(img)
    flat = arr.flatten()

    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & ~1) | bit

    new_arr = flat.reshape(arr.shape)
    stego = Image.fromarray(new_arr.astype('uint8'), mode=img.mode)
    return stego


def decode_image_lsb(img: Image.Image) -> bytes:
    arr = np.array(img)
    flat = arr.flatten()
    bits = [int(x & 1) for x in flat]

    raw = _bits_to_bytes(bits)
    sentinel = b"<<<END>>>"
    idx = raw.find(sentinel)
    if idx == -1:
        return raw.rstrip(b"\x00")
    return raw[:idx]

# --------------------------- Utility functions: Audio LSB (WAV 16-bit) ---------------------------

def read_wav_bytes(wav_bytes: bytes):
    wf = wave.open(io.BytesIO(wav_bytes), 'rb')
    params = wf.getparams()
    frames = wf.readframes(params.nframes)
    wf.close()

    sampwidth = params.sampwidth
    if sampwidth != 2:
        raise ValueError('Only 16-bit PCM WAV supported in this demo.')

    num_samples = params.nframes * params.nchannels
    fmt = '<' + 'h' * num_samples
    samples = struct.unpack(fmt, frames)
    samples = np.array(samples, dtype=np.int16)
    return params, samples


def write_wav_bytes(params, samples: np.ndarray) -> bytes:
    out_io = io.BytesIO()
    wf = wave.open(out_io, 'wb')
    wf.setparams(params)
    frames = struct.pack('<' + ('h' * samples.size), *samples.tolist())
    wf.writeframes(frames)
    wf.close()
    return out_io.getvalue()


def audio_capacity(params) -> int:
    return params.nframes * params.nchannels


def encode_audio_lsb(wav_bytes: bytes, secret: bytes) -> bytes:
    params, samples = read_wav_bytes(wav_bytes)
    sentinel = b"<<<END>>>"
    data = secret + sentinel
    bits = _text_to_bits(data)

    cap = audio_capacity(params)
    if len(bits) > cap:
        raise ValueError(f"Message too large for audio capacity ({len(bits)} bits needed, {cap} available)")

    flat = samples.flatten()
    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & ~1) | bit

    new_samples = flat.astype(np.int16)
    out_bytes = write_wav_bytes(params, new_samples)
    return out_bytes


def decode_audio_lsb(wav_bytes: bytes) -> bytes:
    params, samples = read_wav_bytes(wav_bytes)
    flat = samples.flatten()
    bits = [int(x & 1) for x in flat]
    raw = _bits_to_bytes(bits)
    sentinel = b"<<<END>>>"
    idx = raw.find(sentinel)
    if idx == -1:
        return raw.rstrip(b"\x00")
    return raw[:idx]

# --------------------------- Streamlit UI ---------------------------

col1, col2 = st.columns(2)

with col1:
    st.header("Image Steganography (LSB)")
    img_file = st.file_uploader("Upload image (PNG recommended)", type=["png", "jpg", "jpeg"] , key='img_uploader')
    img = None
    if img_file is not None:
        try:
            img = Image.open(img_file).convert('RGBA')
            st.image(img, caption='Original image', use_column_width=True)
            cap_bits = image_capacity(img)
            st.caption(f"Embedding capacity: {cap_bits} bits ({cap_bits//8} bytes)")
        except Exception as e:
            st.error(f"Could not open image: {e}")

    img_message = st.text_area("Text message to hide (image)", height=120)
    img_file_msg = st.file_uploader("Or upload a small text file to hide (optional)", type=["txt"], key='img_msg_file')

    if st.button("Encode into image"):
        if img is None:
            st.error("Please upload an image first.")
        else:
            secret = b""
            if img_file_msg is not None:
                secret = img_file_msg.read()
            else:
                secret = img_message.encode('utf-8')
            try:
                stego = encode_image_lsb(img, secret)
                bio = io.BytesIO()
                stego.save(bio, format='PNG')
                bio.seek(0)
                st.success("Message encoded into image (PNG). Download below.")
                st.image(stego, caption='Stego image (in-memory)', use_column_width=True)
                st.download_button('Download stego image (PNG)', data=bio, file_name='stego_image.png')
                st.session_state['last_stego_image_bytes'] = bio.getvalue()
            except Exception as e:
                st.error(f"Encoding failed: {e}")

    if st.button("Decode from last stego image"):
        sb = st.session_state.get('last_stego_image_bytes')
        if not sb:
            st.error("No stego image found in session.")
        else:
            try:
                img2 = Image.open(io.BytesIO(sb))
                extracted = decode_image_lsb(img2)
                try:
                    text = extracted.decode('utf-8', errors='replace')
                except:
                    text = str(extracted)
                st.code(text)
                st.download_button('Download extracted message (txt)', data=extracted, file_name='extracted_image_message.txt')
            except Exception as e:
                st.error(f"Decoding failed: {e}")

with col2:
    st.header("Audio Steganography (WAV LSB)")
    wav_file = st.file_uploader("Upload WAV file (16-bit PCM)", type=["wav"], key='wav_uploader')
    if wav_file is not None:
        try:
            data = wav_file.read()
            params, samples = read_wav_bytes(data)
            st.caption(f"Audio: {params.nchannels} channels, {params.sampwidth*8}-bit, {params.framerate} Hz, {params.nframes} frames")
            st.audio(data)
            st.caption(f"Embedding capacity: {audio_capacity(params)} bits ({audio_capacity(params)//8} bytes)")
            st.session_state['uploaded_wav_bytes'] = data
        except Exception as e:
            st.error(f"Could not read WAV: {e}")

    wav_message = st.text_area("Text message to hide (audio)", height=120)
    wav_msg_file = st.file_uploader("Or upload a small text file to hide (optional)", type=["txt"], key='wav_msg_file')

    if st.button('Encode into audio'):
        wb = st.session_state.get('uploaded_wav_bytes')
        if not wb:
            st.error('Please upload a WAV file first.')
        else:
            secret = b""
            if wav_msg_file is not None:
                secret = wav_msg_file.read()
            else:
                secret = wav_message.encode('utf-8')
            try:
                out_bytes = encode_audio_lsb(wb, secret)
                st.success('Message encoded into WAV. Download below.')
                st.audio(out_bytes)
                st.download_button('Download stego audio (WAV)', data=out_bytes, file_name='stego_audio.wav')
                st.session_state['last_stego_wav_bytes'] = out_bytes
            except Exception as e:
                st.error(f"Audio encode failed: {e}")

    if st.button('Decode from last stego audio'):
        sb = st.session_state.get('last_stego_wav_bytes')
        if not sb:
            st.error('No stego audio found in session.')
        else:
            try:
                extracted = decode_audio_lsb(sb)
                try:
                    text = extracted.decode('utf-8', errors='replace')
                except:
                    text = str(extracted)
                st.code(text)
                st.download_button('Download extracted message (txt)', data=extracted, file_name='extracted_audio_message.txt')
            except Exception as e:
                st.error(f"Decoding failed: {e}")