"""FastAPI sidecar exposing MIDI import, generation, FIM, and export locally."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from midimaster.generate import (
    ENSEMBLE_PRESETS,
    SCALE_INTERVALS,
    generate_arrangement_slots,
    generate_ranked_infill_variants,
    infill_bar_span_on_midi,
    load_trained_model,
)
from midimaster.instruments import (
    EXTENDED_INSTRUMENTS,
    GM_PROGRAM_NAMES,
    ROLE_TO_ID,
    TRACK_ROLES,
    get_instrument_name,
)
from midimaster.metrics import evaluate_slots_quality
from midimaster.model import MidiMasterModel, MidiModelConfig, build_model_from_profile
from midimaster.routing import (
    ImportedArrangement,
    TrackSlotSpec,
    allocate_slot_channels,
    detect_chords_from_slots,
    export_slots_to_midi_bytes,
    import_midi_to_slots,
)
from midimaster.tokenizer import MidiMasterTokenizer
from sidecar.device import (
    backend_name,
    default_device,
    describe_device,
    device_catalog,
    normalize_device,
    resolve_torch_device,
    startup_device,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
DEFAULT_CKPT = Path(os.environ.get("MIDIMASTER_CHECKPOINT", "")) if os.environ.get("MIDIMASTER_CHECKPOINT") else None
PRESETS = [
    {"id": "image_ensemble", "name": "Image Ensemble 13-Track"},
    {"id": "east_west_cinematic", "name": "East-West Cinematic"},
    {"id": "chinese_folk_quintet", "name": "Chinese Folk Quintet"},
    {"id": "modern_c_pop_ballad", "name": "Modern C-Pop Ballad"},
]
MAX_GENERATION_BARS = 256


def _slot_from_payload(data: Dict[str, Any]) -> TrackSlotSpec:
    return TrackSlotSpec(
        slot_idx=int(data.get("slot_idx", 0)),
        label=str(data.get("label", "")),
        inst_id=int(data.get("inst_id", 0)),
        role_id=int(data.get("role_id", 3)),
        channel_1based=int(data.get("channel_1based", data.get("channel", 1))),
        state=str(data.get("state", "LOCK")).upper(),
        is_drum=bool(data.get("is_drum", False)),
        notes=[dict(n) for n in data.get("notes", [])],
        pitch_bends=[dict(n) for n in data.get("pitch_bends", [])],
        sustain_pedals=[dict(n) for n in data.get("sustain_pedals", [])],
    )


def _validated_slots(payload: Dict[str, Any], *, allow_empty: bool = False) -> List[TrackSlotSpec]:
    raw = payload.get("slots")
    if not isinstance(raw, list) or (not raw and not allow_empty):
        raise ValueError("slots must be a non-empty list")
    slots = [_slot_from_payload(item) for item in raw]
    if len({slot.slot_idx for slot in slots}) != len(slots):
        raise ValueError("slot_idx values must be unique")
    for slot in slots:
        if not 0 <= slot.inst_id <= 139:
            raise ValueError(f"slot {slot.slot_idx} has invalid inst_id={slot.inst_id}")
        if not 0 <= slot.role_id <= 6:
            raise ValueError(f"slot {slot.slot_idx} has invalid role_id={slot.role_id}")
        if not 1 <= slot.channel_1based <= 16:
            raise ValueError(f"slot {slot.slot_idx} channel must be in 1..16")
        if slot.state not in {"LOCK", "INFILL", "MUTE"}:
            raise ValueError(f"slot {slot.slot_idx} has invalid state={slot.state!r}")
    return slots


def _validate_active_channels(slots: List[TrackSlotSpec]) -> None:
    channels: Dict[int, int] = {}
    for slot in slots:
        if slot.state == "MUTE":
            continue
        if slot.is_drum or slot.inst_id == 128 or slot.role_id == ROLE_TO_ID["DRUMS"]:
            if slot.channel_1based != 10:
                raise ValueError("Drum slots must use MIDI channel 10")
            continue
        if slot.channel_1based == 10:
            raise ValueError("MIDI channel 10 is reserved for drums")
        other = channels.get(slot.channel_1based)
        if other is not None:
            raise ValueError(f"Active slots {other} and {slot.slot_idx} share MIDI channel {slot.channel_1based}")
        channels[slot.channel_1based] = slot.slot_idx


def _slot_json(slot: TrackSlotSpec) -> Dict[str, Any]:
    value = asdict(slot)
    value["channel"] = slot.channel_1based
    return value


class ModelService:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.model: Optional[MidiMasterModel] = None
        self.tokenizer = MidiMasterTokenizer()
        self.device = torch.device("cpu")
        self.device_name = describe_device(self.device)
        self.requested_device = default_device()
        self.profile = "tiny"
        self.checkpoint_path: Optional[str] = None
        self.is_fallback = True
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="midimaster-job")
        startup = startup_device()
        if DEFAULT_CKPT and DEFAULT_CKPT.is_dir():
            self.load(str(DEFAULT_CKPT), fallback=False, device=startup)
        else:
            self.load(None, fallback=True, profile="tiny", device=startup, seed=0)

    def load(self, ckpt: Optional[str], fallback: bool, profile: str = "tiny", device: str = "cpu", seed: int = 0) -> Dict[str, Any]:
        with self.lock:
            requested = normalize_device(device)
            next_device = resolve_torch_device(requested)
            if fallback:
                if profile not in ("tiny", "small", "medium"):
                    raise ValueError("profile must be tiny, small, or medium")
                with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg_data = yaml.safe_load(f)
                torch.manual_seed(int(seed))
                next_model = build_model_from_profile(cfg_data["model_profiles"][profile], self.tokenizer.vocab_size).to(next_device).eval()
                self.model = next_model
                self.device = next_device
                self.requested_device = requested
                self.device_name = describe_device(next_device)
                self.profile = profile
                self.checkpoint_path = None
                self.is_fallback = True
            else:
                if not ckpt:
                    raise ValueError("ckpt_dir is required when fallback is false")
                ckpt_path = Path(ckpt)
                config_file = ckpt_path / "config.json"
                weights_file = ckpt_path / "model.safetensors"
                if not config_file.is_file() or not weights_file.is_file():
                    raise ValueError("checkpoint must contain config.json and model.safetensors")
                metadata = json.loads(config_file.read_text(encoding="utf-8"))
                model_cfg = metadata.get("config", {})
                if int(model_cfg.get("vocab_size", -1)) != 852:
                    raise ValueError("checkpoint vocab_size must be 852")
                next_model, next_tokenizer = load_trained_model(ckpt_path, device=next_device)
                self.model, self.tokenizer = next_model, next_tokenizer
                self.device = next_device
                self.requested_device = requested
                self.device_name = describe_device(next_device)
                self.profile = self._profile_from_model(next_model)
                self.checkpoint_path = str(ckpt_path.resolve())
                self.is_fallback = False
            print(
                f"[Sidecar] Model ready | device={backend_name(self.device)} ({self.device_name})"
                f" | profile={self.profile} | fallback={self.is_fallback}",
                flush=True,
            )
            return self.metadata()

    @staticmethod
    def _profile_from_model(model: MidiMasterModel) -> str:
        if model.cfg.n_layer >= 16:
            return "medium"
        if model.cfg.n_layer >= 8:
            return "small"
        return "tiny"

    def metadata(self) -> Dict[str, Any]:
        return {
            "model_loaded": self.model is not None,
            "is_fallback": self.is_fallback,
            "checkpoint_path": self.checkpoint_path,
            "profile": self.profile,
            "device": self.device.type,
            "device_backend": backend_name(self.device),
            "device_name": self.device_name,
            "requested_device": self.requested_device,
            "vocab_size": self.tokenizer.vocab_size,
        }

    def health(self) -> Dict[str, Any]:
        active = sum(1 for j in self._jobs.values() if j["status"] == "running")
        catalog = device_catalog(self.requested_device, self.device)
        return {
            "status": "ok",
            **self.metadata(),
            "active_jobs": active,
            "devices": catalog["devices"],
        }

    def _run_ranked_infill_variants(
        self,
        *,
        slots: List[TrackSlotSpec],
        target_idxs: List[int],
        start_bar: int,
        end_bar: int,
        bars: int,
        bpm: float,
        time_sig: str,
        chords: Any,
        sampling: Dict[str, Any],
        payload: Dict[str, Any],
        progress: Any = None,
    ) -> Dict[str, Any]:
        """Rank 1-6 polished infill options for the request and expose every option."""
        n_variants = max(1, min(6, int(payload.get("n_variants", 3))))
        ticks_per_beat = int(payload.get("ticks_per_beat", 480))
        if progress is not None:
            progress({"stage": "variants", "variants": n_variants, "targets": target_idxs,
                      "bar_start": start_bar, "bar_end": end_bar})
        variants = generate_ranked_infill_variants(
            model=self.model,
            tok=self.tokenizer,
            device=self.device,
            input_source=slots,
            task="barspan",
            target_slot_idxs=target_idxs,
            bar_start=start_bar,
            bar_end=end_bar,
            n_variants=n_variants,
            base_seed=int(sampling.get("seed") or 7),
            bpm=bpm,
            time_sig=time_sig,
            ticks_per_beat=ticks_per_beat,
            chords=chords,
            chord_bias=float(sampling.get("chord_bias", 1.25)),
            scale=str(payload.get("scale", "OTHER")),
            root_pc=int(payload.get("root_pc", 0)),
            scale_lock=bool(payload.get("scale_lock", False)),
            density=str(sampling.get("density", "MED")),
            density_bias=float(sampling.get("density_bias", 0.0)),
            expression_depth=float(sampling.get("expression_depth", 1.0)),
            temperature=float(sampling["temperature"]) if sampling.get("temperature") is not None else None,
            arranger_guidance=sampling.get("arranger_guidance") if isinstance(sampling.get("arranger_guidance"), dict) else None,
        )
        if not variants:
            raise RuntimeError("ranked infill produced no variants")

        best = variants[0]
        total_bars = max(int(bars), end_bar + 1)
        expected_scale = (
            str(payload.get("scale"))
            if bool(payload.get("scale_lock", False)) and str(payload.get("scale")) in SCALE_INTERVALS
            else None
        )
        quality = evaluate_slots_quality(
            best.slots,
            total_bars=total_bars,
            time_sig=time_sig,
            ticks_per_beat=ticks_per_beat,
            expected_scale=expected_scale,
        )
        target_set = set(target_idxs)
        detected = detect_chords_from_slots(best.slots, total_bars, time_sig, ticks_per_beat)
        chords_used = [str(chord) for chord in detected[start_bar : end_bar + 1]]
        total_tokens = sum(int(variant.tokens_generated) for variant in variants)
        total_elapsed = sum(float(variant.elapsed_ms) for variant in variants)

        variants_json: List[Dict[str, Any]] = []
        for index, variant in enumerate(variants):
            variants_json.append(
                {
                    "index": index,
                    "rank": index + 1,
                    "score": round(float(variant.score_value), 4),
                    "temperature": float(variant.temperature),
                    "seed": int(variant.seed),
                    "generated_note_count": sum(
                        len(slot.notes) for slot in variant.slots if slot.slot_idx in target_set
                    ),
                    "tokens_generated": int(variant.tokens_generated),
                    "elapsed_ms": float(variant.elapsed_ms),
                    "temperature_label": f"T={variant.temperature:.2f}",
                    "slots": [_slot_json(slot) for slot in variant.slots],
                    "midi_base64": base64.b64encode(variant.midi_bytes).decode("ascii"),
                }
            )

        return {
            "status": "completed",
            "mode": "infill_variants",
            "bar_span": {"bar_start": start_bar, "bar_end": end_bar},
            "target_slot_idxs": target_idxs,
            "best_variant_index": 0,
            "variants": variants_json,
            "elapsed_ms": total_elapsed,
            "tokens_generated": total_tokens,
            "tokens_per_sec": total_tokens / max(1e-6, total_elapsed / 1000.0),
            "quality_report": quality,
            "slots": variants_json[0]["slots"],
            "chords_used": chords_used,
            "chord_conditioning": {
                "source": "manual_progression" if chords else "confidence_gated_context",
                "chords": chords_used,
            },
            "midi_base64": variants_json[0]["midi_base64"],
        }

    def _run_generation(self, payload: Dict[str, Any], cancel_event: Optional[threading.Event] = None, progress=None) -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("No model loaded")
        sampling = payload.get("sampling") or {}
        slots = _validated_slots(payload) if "slots" in payload else []
        if slots:
            _validate_active_channels(slots)
            if not any(slot.state != "MUTE" for slot in slots):
                raise ValueError("at least one slot must be active")
        mode = str(payload.get("mode", "new_arrangement")).lower()
        if mode not in {"new_arrangement", "fim_infill", "infill", "bar_span_fim"}:
            raise ValueError(f"unsupported generation mode {mode!r}")
        bpm = float(payload.get("bpm", 96.0))
        time_sig = str(payload.get("time_sig", "4_4"))
        bars = int(payload.get("bars", 8))
        if not 1 <= bars <= MAX_GENERATION_BARS:
            raise ValueError(f"bars must be in 1..{MAX_GENERATION_BARS}")
        chords = payload.get("chords")
        if mode in ("fim_infill", "infill", "bar_span_fim"):
            mask = payload.get("mask_span") or {}
            raw_targets = payload.get("target_slot_idxs")
            if isinstance(raw_targets, list) and raw_targets:
                target_idxs = sorted({int(t) for t in raw_targets})
            else:
                single = payload.get("target_slot_idx")
                if single is None:
                    single = next((s.slot_idx for s in slots if s.state == "INFILL"), None)
                if single is None:
                    raise ValueError("target_slot_idx/target_slot_idxs or an INFILL slot is required for FIM")
                target_idxs = [int(single)]
            start_bar = int(mask.get("bar_start", 0))
            end_bar = int(mask.get("bar_end", bars - 1))
            if start_bar < 0 or end_bar < start_bar or end_bar >= bars:
                raise ValueError("FIM mask_span must satisfy 0 <= bar_start <= bar_end < bars")
            for target in target_idxs:
                target_slot = next((slot for slot in slots if slot.slot_idx == target), None)
                if target_slot is None:
                    raise ValueError(f"target_slot_idx={target} not found in slots")
                if target_slot.state == "MUTE":
                    raise ValueError(f"target_slot_idx={target} is muted")

            # The standalone contract uses ``mode=infill`` for ranked options.
            # Keep legacy ``fim_infill`` callers single-result unless they opt in.
            if mode == "infill" and "variants" not in payload and "n_variants" not in payload:
                want_variants = True
            else:
                want_variants = bool(payload.get("variants", False)) or int(payload.get("n_variants", 1)) > 1
            if want_variants:
                res_payload = self._run_ranked_infill_variants(
                    slots=slots,
                    target_idxs=target_idxs,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    bars=bars,
                    bpm=bpm,
                    time_sig=time_sig,
                    chords=chords,
                    sampling=sampling,
                    payload=payload,
                    progress=progress,
                )
            else:
                res = infill_bar_span_on_midi(
                    model=self.model, tok=self.tokenizer, device=self.device, input_source=slots,
                    target_slot_idx=target_idxs[0], bar_start=start_bar,
                    bar_end=end_bar, bpm=bpm, time_sig=time_sig, chords=chords,
                    chord_bias=float(sampling.get("chord_bias", 1.25)), scale=str(payload.get("scale", "OTHER")),
                    root_pc=int(payload.get("root_pc", 0)), scale_lock=bool(payload.get("scale_lock", False)),
                    density=str(sampling.get("density", "MED")), density_bias=float(sampling.get("density_bias", 0.0)),
                    expression_depth=float(sampling.get("expression_depth", 1.0)),
                    temperature=float(sampling.get("temperature", 0.9)), top_p=float(sampling.get("top_p", 0.94)),
                    top_k=int(sampling.get("top_k", 40)), max_new_tokens=payload.get("max_new_tokens"),
                    seed=sampling.get("seed"), progress_callback=progress, cancel_event=cancel_event,
                )
                res_payload = {
                    "status": "completed", "elapsed_ms": float(res.elapsed_ms),
                    "tokens_generated": int(res.tokens_generated), "tokens_per_sec": float(res.tokens_per_sec),
                    "quality_report": res.quality_report, "slots": [_slot_json(s) for s in res.slots],
                    "chords_used": res.chords_used, "midi_base64": base64.b64encode(res.midi_bytes).decode("ascii"),
                    "chord_conditioning": {
                        "source": "manual_progression" if chords else "confidence_gated_context",
                        "chords": res.chords_used,
                    },
                }
            return res_payload
        if not slots:
            inst_ids = payload.get("inst_ids")
            preset = payload.get("preset", "image_ensemble")
        else:
            inst_ids, preset = None, None
        res = generate_arrangement_slots(
            model=self.model, tok=self.tokenizer, device=self.device, slots=slots or None,
            preset=preset, inst_ids=inst_ids, bpm=bpm, time_sig=time_sig,
            scale=str(payload.get("scale", "PENTATONIC")), root_pc=int(payload.get("root_pc", 2)),
            scale_lock=bool(payload.get("scale_lock", True)), density=str(sampling.get("density", "MED")),
            density_bias=float(sampling.get("density_bias", 0.0)), bars=bars, chords=chords,
            chord_bias=float(sampling.get("chord_bias", 1.25)),
            expression_depth=float(sampling.get("expression_depth", 1.0)),
            temperature=float(sampling.get("temperature", 0.92)), top_p=float(sampling.get("top_p", 0.94)),
            top_k=int(sampling.get("top_k", 40)), max_new_tokens=int(payload.get("max_new_tokens", 1400)),
            seed=sampling.get("seed"), progress_callback=progress, cancel_event=cancel_event,
        )
        return {
            "status": "completed", "elapsed_ms": float(res.elapsed_ms),
            "tokens_generated": int(res.tokens_generated), "tokens_per_sec": float(res.tokens_per_sec),
            "quality_report": res.quality_report, "slots": [_slot_json(s) for s in res.slots],
            "chords_used": res.chords_used, "midi_base64": base64.b64encode(res.midi_bytes).decode("ascii"),
        }

    def submit(self, payload: Dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex
        job = {"job_id": job_id, "status": "queued", "progress": [], "result": None, "error": None, "cancel": threading.Event(), "created": time.time()}
        self._jobs[job_id] = job
        def progress(event: Dict[str, Any]) -> None:
            job["progress"].append(dict(event))
        def work() -> None:
            if job["cancel"].is_set():
                job["status"] = "cancelled"
                return
            job["status"] = "running"
            try:
                with self.lock:
                    result = self._run_generation(payload, job["cancel"], progress)
                if job["cancel"].is_set():
                    job["status"] = "cancelled"
                else:
                    job["result"] = result
                    job["status"] = "completed"
            except Exception as exc:
                job["error"] = str(exc)
                job["status"] = "failed"
        self._executor.submit(work)
        return job_id


service = ModelService()
app = FastAPI(title="MidiMaster Sidecar", version="0.1.0")


def _job_response(job: Dict[str, Any]) -> Dict[str, Any]:
    body = {"job_id": job["job_id"], "status": job["status"]}
    if job["result"]:
        body.update(job["result"])
    if job["error"]:
        body["error"] = job["error"]
    return body


@app.get("/health")
def health() -> Dict[str, Any]:
    return service.health()


@app.get("/devices")
def devices() -> Dict[str, Any]:
    """List inference backends and which ones this PyTorch build can use."""
    return device_catalog(service.requested_device, service.device)


@app.get("/presets")
def presets() -> Dict[str, Any]:
    instruments = [{"id": i, "name": get_instrument_name(i)} for i in range(140)]
    roles = [{"id": i, "name": name} for i, name in enumerate(TRACK_ROLES)]
    preset_entries = []
    for preset in PRESETS:
        preset_id = preset["id"]
        data_key = "modern_cpop_ballad" if preset_id == "modern_c_pop_ballad" else preset_id
        raw_slots = ENSEMBLE_PRESETS[data_key]
        slots = [
            TrackSlotSpec(
                slot_idx=index,
                label=str(item["label"]),
                inst_id=int(item["inst_id"]),
                role_id=ROLE_TO_ID[str(item["role"])],
                channel_1based=10 if bool(item.get("is_drum", False)) else index + 1,
                state="LOCK",
                is_drum=bool(item.get("is_drum", False)),
            )
            for index, item in enumerate(raw_slots)
        ]
        allocated = allocate_slot_channels(slots)
        preset_entries.append({
            **preset,
            "slots": [_slot_json(slot) for slot in allocated],
        })
    return {"presets": preset_entries, "instruments": instruments, "roles": roles}


@app.post("/models/load")
def load_model(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return service.load(payload.get("ckpt_dir") or payload.get("checkpoint_path"), bool(payload.get("fallback", False)), str(payload.get("profile", "tiny")), str(payload.get("device", "cpu")), int(payload.get("seed", 0)))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _serialize_imported(arr: ImportedArrangement) -> Dict[str, Any]:
    return {
        "bpm": arr.bpm, "time_sig": arr.time_sig, "time_sig_num": arr.time_sig_num,
        "time_sig_den": arr.time_sig_den, "ticks_per_beat": arr.ticks_per_beat,
        "total_bars": arr.total_bars, "detected_chords": arr.detected_chords,
        "slots": [_slot_json(s) for s in arr.slots], "key_sig": arr.key_sig, "metadata": arr.metadata,
    }


@app.post("/midi/import")
async def midi_import(request: Request) -> Dict[str, Any]:
    try:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=422, detail="Multipart field 'file' is required")
            source = await upload.read()
        else:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise HTTPException(status_code=422, detail="Expected a JSON object")
            if not payload.get("file_path"):
                raise HTTPException(status_code=422, detail="Upload a MIDI file or provide file_path")
            source = Path(str(payload["file_path"]))
            if not source.is_file():
                raise HTTPException(status_code=404, detail="MIDI file not found")
        return _serialize_imported(import_midi_to_slots(source))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/midi/detect-chords")
def midi_detect_chords(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if "total_bars" not in payload:
            raise ValueError("total_bars is required")
        total_bars = int(payload["total_bars"])
        if total_bars < 1:
            raise ValueError("total_bars must be positive")
        slots = _validated_slots(payload, allow_empty=True)
        chords = detect_chords_from_slots(slots, total_bars, str(payload.get("time_sig", "4_4")), int(payload.get("ticks_per_beat", 480)), only_locked=bool(payload.get("locked_only", payload.get("only_locked", False))))
        return {"detected_chords": chords, "chords": chords}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/midi/export")
def midi_export(payload: Dict[str, Any]) -> Response:
    try:
        slots = _validated_slots(payload)
        bpm = float(payload.get("bpm", 120))
        if not 0.0 < bpm <= 400.0:
            raise ValueError("bpm must be in (0, 400]")
        slot_idx = payload.get("slot_idx")
        if slot_idx is not None and not any(s.slot_idx == int(slot_idx) for s in slots):
            raise ValueError(f"slot_idx={slot_idx} not found")
        data = export_slots_to_midi_bytes(slots, bpm, str(payload.get("time_sig", "4_4")), int(payload.get("ticks_per_beat", 480)), slot_idx)
        filename = Path(str(payload.get("filename", "midimaster.mid"))).name
        return Response(
            content=data,
            media_type="audio/midi",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _validate_generation_request(payload: Dict[str, Any]) -> None:
    mode = str(payload.get("mode", "new_arrangement")).lower()
    if mode not in {"new_arrangement", "fim_infill", "infill", "bar_span_fim"}:
        raise ValueError(f"unsupported generation mode {mode!r}")
    bars = int(payload.get("bars", 8))
    if not 1 <= bars <= MAX_GENERATION_BARS:
        raise ValueError(f"bars must be in 1..{MAX_GENERATION_BARS}")
    slots = _validated_slots(payload) if "slots" in payload else []
    if slots:
        _validate_active_channels(slots)
        if not any(s.state != "MUTE" for s in slots):
            raise ValueError("at least one slot must be active")
    if mode in {"fim_infill", "infill", "bar_span_fim"}:
        mask = payload.get("mask_span") or {}
        raw_targets = payload.get("target_slot_idxs")
        if isinstance(raw_targets, list) and raw_targets:
            targets = sorted({int(t) for t in raw_targets})
        else:
            target_idx = payload.get("target_slot_idx")
            if target_idx is None:
                raise ValueError("target_slot_idx is required for FIM")
            targets = [int(target_idx)]
        start = int(mask.get("bar_start", 0))
        end = int(mask.get("bar_end", bars - 1))
        if start < 0 or end < start or end >= bars:
            raise ValueError("FIM mask_span must satisfy 0 <= bar_start <= bar_end < bars")
        for target in targets:
            if not any(s.slot_idx == target for s in slots):
                raise ValueError(f"target_slot_idx={target} not found in slots")
        if "n_variants" in payload and not 1 <= int(payload.get("n_variants", 1)) <= 6:
            raise ValueError("n_variants must be in 1..6")


@app.post("/generate")
def generate(payload: Dict[str, Any]) -> JSONResponse:
    try:
        _validate_generation_request(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if payload.get("async_job"):
        job_id = service.submit(payload)
        return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)
    try:
        with service.lock:
            result = service._run_generation(payload)
        return JSONResponse({"job_id": uuid.uuid4().hex, **result})
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    job = service._jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_response(job)


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    job = service._jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job["cancel"].set()
    if job["status"] not in ("completed", "failed"):
        job["status"] = "cancelled"
    return {"job_id": job_id, "status": job["status"]}


@app.websocket("/ws/jobs/{job_id}")
async def ws_job(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    job = service._jobs.get(job_id)
    if job is None:
        await websocket.send_json({"job_id": job_id, "status": "failed", "error": "Job not found"})
        await websocket.close(code=1008)
        return
    cursor = 0
    try:
        while True:
            while cursor < len(job["progress"]):
                # Progress events are non-terminal even when the worker has just
                # finished; reserve ``completed`` for the final result frame so
                # WS consumers cannot stop before receiving the authoritative totals.
                await websocket.send_json({"job_id": job_id, "status": "running", **job["progress"][cursor]})
                cursor += 1
            if job["status"] in ("completed", "failed", "cancelled"):
                terminal = dict(job["progress"][-1]) if job["progress"] else {}
                terminal.update(_job_response(job))
                await websocket.send_json(terminal)
                break
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return
    finally:
        try:
            await websocket.close()
        except RuntimeError:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("MIDIMASTER_SIDECAR_PORT", "8765")))
