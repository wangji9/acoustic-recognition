"""Released DCASE-listed audio encoders with clip-level embedding output."""

from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import torchaudio


FEATURES = {"beats", "eat", "ced", "fisher", "encodec", "clap", "panns", "openbeats", "muq",
            "qwen-omni-audio", "m2d", "audiomae-plusplus", "audioldm", "audioldm2", "tangoflux",
            "wav2vec2", "unispeech"}
TOKEN_FEATURES = {"beats_segments", "beats_intervention_segments", "eat_segments", "m2d_segments", "fisher_segments", "clap_time"}


@lru_cache(maxsize=1)
def encoder(name, device):
    from transformers import (AutoConfig, AutoFeatureExtractor, AutoModel, AutoModelForAudioClassification,
                              ClapAudioModelWithProjection, EncodecModel, WhisperFeatureExtractor)

    root = Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"])
    path = root / name
    processor = None
    if name == "beats":
        from nassl.feature_extraction_model.beats import FE_BEATs
        model = FE_BEATs()
    elif name == "eat":
        from nassl.feature_extraction_model.eat import FE_EAT
        model = FE_EAT()
    elif name == "ced":
        model = AutoModelForAudioClassification.from_pretrained(path, trust_remote_code=True).encoder
        cfg = model.config
        processor = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=cfg.n_fft, win_length=cfg.win_size, hop_length=cfg.hop_size,
            f_min=cfg.f_min, f_max=cfg.f_max, n_mels=cfg.n_mels, center=cfg.center,
        ).to(device)
    elif name == "fisher":
        model = AutoModel.from_pretrained(path, trust_remote_code=True)
        processor = torchaudio.transforms.Spectrogram(n_fft=400, hop_length=160, power=1, center=False).to(device)
    elif name == "encodec":
        model = EncodecModel.from_pretrained(path).encoder
    elif name == "clap":
        model = ClapAudioModelWithProjection.from_pretrained(path)
        processor = AutoFeatureExtractor.from_pretrained(path)
    elif name == "panns":
        from panns_inference.models import Cnn14
        model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                      classes_num=527)
        model.load_state_dict(torch.load(path / "cnn14.pth", map_location="cpu", weights_only=True)["model"])
    elif name == "openbeats":
        from openbeats.model import OpenBeats
        model = OpenBeats.from_pretrained(str(path / "ssl.pt"), device=device).encoder
    elif name == "muq":
        from muq import MuQ
        model = MuQ.from_pretrained(path)
    elif name == "m2d":
        upstream = root.parent.parent / "upstream" / "m2d" / "m2d-master"
        sys.path.insert(0, str(upstream))
        from m2d.runtime_audio import RuntimeM2D
        model = RuntimeM2D(weight_file=str(path / "m2d_vit_base-80x608p16x16-221006-mr7_enconly" /
                                           "checkpoint-300.pth"), encoder_only=True)
    elif name == "audiomae-plusplus":
        upstream = root.parent.parent / "upstream" / "audiomae-plusplus" / "audiomae-plusplus-official-main"
        sys.path.insert(0, str(upstream))
        from hear_api.runtime import RuntimeMAE
        config = import_module("configs.maepp_tiny_200_16x4").get_config()
        model = RuntimeMAE(config, str(path / "maepp_tiny_200_16x4"), precision="float16")
        model.local_batch_size = 8
    elif name in ("audioldm", "audioldm2"):
        from diffusers import AutoencoderKL
        model = AutoencoderKL.from_pretrained(path)
        processor = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=1024, hop_length=160, n_mels=64, power=1,
            norm="slaney", mel_scale="slaney",
        ).to(device)
    elif name == "tangoflux":
        from diffusers import AutoencoderOobleck
        from safetensors.torch import load_file
        model = AutoencoderOobleck()
        model.load_state_dict(load_file(path / "vae.safetensors"))
    elif name in ("wav2vec2", "unispeech"):
        model = AutoModel.from_pretrained(path)
    else:
        from safetensors.torch import load_file
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder
        path = root / "qwen-omni"
        config = AutoConfig.from_pretrained(path).thinker_config.audio_config
        config._attn_implementation = "sdpa"
        model = Qwen2_5OmniAudioEncoder(config).to(dtype=torch.bfloat16)
        model.load_state_dict(load_file(path / "audio.safetensors"))
        processor = WhisperFeatureExtractor.from_pretrained(path)
    return model.eval().to(device), processor


@lru_cache(maxsize=4)
def resampler(rate, device):
    return torchaudio.transforms.Resample(16000, rate).to(device)


def pooled(model, processor, wave, feature, device):
    if feature in ("beats", "eat"):
        return model(wave).mean(dim=1)
    if feature == "ced":
        mel = 10 * processor(wave).clamp_min(1e-10).log10()
        mel = torch.maximum(mel, mel.amax(dim=(1, 2), keepdim=True) - 120)
        return model(mel).logits.mean(dim=1)
    if feature == "fisher":
        spec = (processor(wave - wave.mean(dim=-1, keepdim=True)).transpose(1, 2) + 1e-10).log()
        spec = (spec + 3.017344307886898) / (2 * 2.1531635155379805)
        width = model.cfg.band_width
        bands = max(width, spec.shape[-1] // width * width)
        spec = F.pad(spec[..., :bands], (0, max(0, bands - spec.shape[-1])))
        return model.extract_features(spec.unsqueeze(1))
    if feature == "encodec":
        return model(resampler(24000, device)(wave).unsqueeze(1)).mean(dim=-1)
    if feature == "clap":
        signal = resampler(48000, device)(wave).cpu().numpy()
        inputs = processor(list(signal), sampling_rate=48000, return_tensors="pt", truncation="rand_trunc")
        return model(**inputs.to(device)).audio_embeds
    if feature == "panns":
        return model(resampler(32000, device)(wave))["embedding"]
    if feature == "openbeats":
        lengths = torch.full((len(wave),), wave.shape[1], device=device)
        tokens, _, _ = model(wave, lengths, waveform_input=True)
        return tokens.mean(dim=1)
    if feature == "muq":
        return model(resampler(24000, device)(wave), output_hidden_states=False).last_hidden_state.mean(dim=1)
    if feature in ("m2d", "audiomae-plusplus"):
        return model.get_scene_embeddings(wave)
    if feature in ("audioldm", "audioldm2"):
        normalized = wave - wave.mean(dim=-1, keepdim=True)
        normalized *= 0.5 / normalized.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        mel = processor(normalized).clamp_min(1e-5).log()
        mel = F.pad(mel[..., :1024], (0, max(0, 1024 - mel.shape[-1])))
        latents = model.encode(mel.transpose(1, 2).unsqueeze(1)).latent_dist.mode()
        return latents.mean(dim=2).flatten(1)
    if feature == "tangoflux":
        waveform = resampler(44100, device)(wave).unsqueeze(1).expand(-1, 2, -1)
        return model.encode(waveform).latent_dist.mode().mean(dim=-1)
    if feature in ("wav2vec2", "unispeech"):
        centered = wave - wave.mean(dim=-1, keepdim=True)
        normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + 1e-7).sqrt()
        return model(normalized).last_hidden_state.mean(dim=1)

    inputs = processor(list(wave.cpu().numpy()), sampling_rate=16000, padding="longest",
                       return_attention_mask=True, return_tensors="pt", device=str(device)).to(device)
    keep = inputs.attention_mask.bool()
    lengths = keep.sum(dim=1)
    mel = inputs.input_features.transpose(1, 2)[keep].transpose(0, 1).to(model.dtype)
    after_cnn, output_lengths = model._get_feat_extract_output_lengths(lengths)
    tokens = model(mel, feature_lens=lengths, aftercnn_lens=after_cnn).last_hidden_state
    return torch.stack([clip.float().mean(dim=0) for clip in tokens.split(output_lengths.tolist())])


def representation(wave, feature, device):
    model, processor = encoder(feature, device)
    if feature in ("ced", "fisher", "clap", "audioldm", "audioldm2") and wave.shape[-1] > 160000:
        first = pooled(model, processor, wave[:, :160000], feature, device)
        last = pooled(model, processor, wave[:, -160000:], feature, device)
        result = (first + last) * 0.5
    else:
        result = pooled(model, processor, wave, feature, device)
    return result.float().unsqueeze(1)


def beats_layers(wave, device):
    model, _ = encoder("beats", device)
    layers = model.backbone.encoder.layers
    middle = []

    def capture(_layer, _inputs, output):
        middle.append(output[0].mean(dim=0))

    hook = layers[(len(layers) - 1) // 2].register_forward_hook(capture)
    try:
        last = model(wave)
    finally:
        hook.remove()
    return torch.stack((last.mean(dim=1), last.std(dim=1, correction=0), middle[0]), dim=1)


def clip_tokens(wave, feature, device):
    if feature == "beats_intervention_segments":
        generator = torch.Generator(device=device).manual_seed(712)
        noise = torch.randn((len(wave), 1, wave.shape[-1]), generator=generator, device=device)
        noise = F.avg_pool1d(noise, 31, 1, 15)
        noise = noise / noise.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        level = wave[:, :1].square().mean(dim=-1, keepdim=True).sqrt()
        gains = wave.new_tensor([0.2, 0.4])[None, :, None]
        perturbed = wave + gains * noise * level
        return torch.cat((clip_tokens(wave, "beats_segments", device),
                          clip_tokens(perturbed, "beats_segments", device)), dim=1)
    if feature == "clap_time":
        model, processor = encoder("clap", device)
        start = max(0, (wave.shape[-1] - 160000) // 2)
        crop = wave[:, 0, start:start + 160000]
        signal = resampler(48000, device)(crop).cpu().numpy()
        inputs = processor(list(signal), sampling_rate=48000, padding="pad", truncation="rand_trunc",
                           return_tensors="pt").to(device)
        maps = model(**inputs).last_hidden_state
        valid = max(1, round(maps.shape[-1] * crop.shape[-1] / 160000))
        frames = maps[..., :valid].mean(dim=2)
        return F.adaptive_avg_pool1d(frames, 8).transpose(1, 2).float().unsqueeze(1)

    name = feature.removesuffix("_segments")
    model, processor = encoder(name, device)
    channels = wave if name == "beats" else wave[:, :1]
    segments = F.pad(channels, (0, -channels.shape[-1] % 8)).unflatten(-1, (8, -1))
    flat = segments.flatten(0, 2)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        result = pooled(model, processor, flat, name, device)
    return result.float().unflatten(0, segments.shape[:3])
