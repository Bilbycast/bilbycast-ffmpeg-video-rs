// Copyright (c) 2026 Softside Tech Pty Ltd. All rights reserved.
// SPDX-License-Identifier: MPL-2.0

//! Pure Rust types for video codec operations.
//!
//! This crate has zero C dependencies. It provides shared types used by both
//! the `video-engine` safe wrapper and `bilbycast-edge`.

use thiserror::Error;

/// Supported video codecs for decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    Hevc,
    /// MPEG-2 video (also covers MPEG-1 — the libavcodec `mpeg2video`
    /// decoder accepts both since they share the same bitstream syntax
    /// at the slice level).
    Mpeg2,
}

impl VideoCodec {
    /// MPEG-TS stream type identifier.
    pub fn stream_type(self) -> u8 {
        match self {
            VideoCodec::H264 => 0x1B,
            VideoCodec::Hevc => 0x24,
            VideoCodec::Mpeg2 => 0x02,
        }
    }

    /// Try to identify codec from MPEG-TS stream type.
    pub fn from_stream_type(st: u8) -> Option<Self> {
        match st {
            0x01 | 0x02 => Some(VideoCodec::Mpeg2),
            0x1B => Some(VideoCodec::H264),
            0x24 => Some(VideoCodec::Hevc),
            _ => None,
        }
    }
}

impl std::fmt::Display for VideoCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VideoCodec::H264 => write!(f, "H.264"),
            VideoCodec::Hevc => write!(f, "H.265/HEVC"),
            VideoCodec::Mpeg2 => write!(f, "MPEG-2 Video"),
        }
    }
}

/// Pixel format of a decoded video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Planar YUV 4:2:0, 12bpp (the most common decoded format).
    Yuv420p,
    /// Planar YUV 4:2:2, 16bpp.
    Yuv422p,
    /// Planar YUV 4:4:4, 24bpp.
    Yuv444p,
    /// 24-bit packed RGB (used for JPEG input).
    Rgb24,
    /// Planar YUV 4:2:0 with JPEG full range (0-255 luma).
    Yuvj420p,
    /// Planar YUV 4:2:2 with JPEG full range.
    Yuvj422p,
    /// Planar YUV 4:4:4 with JPEG full range.
    Yuvj444p,
    /// 10-bit YUV 4:2:0 (HEVC main 10).
    Yuv420p10le,
    /// Planar 10-bit YUV 4:2:2, little-endian (broadcast 4:2:2 P10).
    Yuv422p10le,
}

/// Destination pixel format for [`VideoScaler`]. Lets callers select between
/// the existing thumbnail-oriented YUVJ420P default and planar broadcast
/// formats required by RFC 4175 packetizers (ST 2110-20 / -23).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalerDstFormat {
    /// Planar YUV 4:2:0, full-range. Existing default (MJPEG-compatible).
    ///
    /// **Not** the right target for a video-encoder feed: libswscale range-
    /// expands limited-range source samples on the way to a `J` format, while
    /// the encoder is opened as `AV_PIX_FMT_YUV420P`, so the stream ends up
    /// carrying full-range samples but signalling limited range. Use
    /// [`Self::Yuv420p8`] for encoder input; keep this for MJPEG / thumbnails.
    Yuvj420p,
    /// Planar YUV 4:2:0, 8-bit, broadcast (limited) range. The correct 4:2:0
    /// target for an encoder feed.
    Yuv420p8,
    /// Planar YUV 4:2:2, 8-bit. Broadcast-range.
    Yuv422p8,
    /// Planar YUV 4:2:2, 10-bit little-endian. Broadcast 10-bit.
    Yuv422p10le,
    /// Planar YUV 4:2:0, 10-bit little-endian. Used when the transcode
    /// pipeline routes a HW-decoded `P010LE` (cuvid / QSV / VAAPI 10-bit
    /// 4:2:0) frame into the SW encoder input plane set, or when an
    /// operator picks `chroma=yuv420p, bit_depth=10` and the input
    /// happens to be 8-bit.
    Yuv420p10le,
    /// Packed BGRA 8-bit (`B G R A` byte order in memory). Matches the
    /// XRGB8888 little-endian framebuffer layout used by Linux KMS dumb
    /// buffers, so a single `sws_scale` writes pixels straight onto the
    /// display.
    Bgra8,
}

/// Configuration for thumbnail generation.
#[derive(Debug, Clone)]
pub struct ThumbnailConfig {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// JPEG quality (1-31, lower is better; ffmpeg mjpeg scale).
    pub quality: u32,
}

impl Default for ThumbnailConfig {
    fn default() -> Self {
        Self {
            width: 320,
            height: 180,
            quality: 5,
        }
    }
}

// ── Audio codec types ──────────────────────────────────────────────────

/// Supported audio codecs for in-process encoding.
///
/// AAC variants are handled by `bilbycast-fdk-aac-rs` — this enum covers
/// the non-AAC codecs that use FFmpeg's libavcodec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioCodecType {
    /// Opus (via libopus). WebRTC standard audio codec.
    Opus,
    /// MPEG-1 Layer II. Legacy broadcast audio.
    Mp2,
    /// AC-3 (Dolby Digital). Broadcast/cinema audio.
    Ac3,
}

impl std::fmt::Display for AudioCodecType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AudioCodecType::Opus => write!(f, "Opus"),
            AudioCodecType::Mp2 => write!(f, "MP2"),
            AudioCodecType::Ac3 => write!(f, "AC-3"),
        }
    }
}

/// Supported audio codecs for in-process **decoding** via libavcodec.
///
/// AAC variants stay on `bilbycast-fdk-aac-rs` (better quality + already
/// in tree); this enum covers the non-AAC broadcast codecs the
/// bilbycast-edge `display` output needs to render to ALSA, plus
/// `AacLatm` for the LATM/LOAS-framed AAC carriage that fdk-aac's
/// transport-layer parser doesn't unwrap on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDecoderCodec {
    /// MPEG-1 Layer II — UK / EU SD broadcast.
    Mp2,
    /// AC-3 (Dolby Digital) — US ATSC broadcast.
    Ac3,
    /// Enhanced AC-3 (Dolby Digital Plus) — UHD, ATSC 3.0.
    Eac3,
    /// Opus — WebRTC and modern web ingest.
    Opus,
    /// AAC carried over LATM/LOAS — `stream_type=0x11` in MPEG-TS,
    /// common on Australian / Asian DVB-T broadcasts (e.g. Seven AU
    /// program 1334) and some HE-AAC contribution feeds. Decoded via
    /// libavcodec's `AAC_LATM` codec id; the splitter strips LOAS sync
    /// (`0x2B7`) + 13-bit length frames.
    AacLatm,
}

impl AudioDecoderCodec {
    /// MPEG-TS stream type identifier (where applicable). Opus over TS
    /// rides on a private stream type with a registration descriptor;
    /// the demuxer takes care of that mapping.
    pub fn ts_stream_type(self) -> u8 {
        match self {
            Self::Mp2 => 0x04,
            Self::Ac3 => 0x81,
            Self::Eac3 => 0x87,
            Self::Opus => 0x06, // private_data — paired with Opus reg descriptor
            Self::AacLatm => 0x11,
        }
    }
}

impl std::fmt::Display for AudioDecoderCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mp2 => write!(f, "MP2"),
            Self::Ac3 => write!(f, "AC-3"),
            Self::Eac3 => write!(f, "E-AC-3"),
            Self::Opus => write!(f, "Opus"),
            Self::AacLatm => write!(f, "AAC-LATM"),
        }
    }
}

/// Configuration for audio encoding.
#[derive(Debug, Clone)]
pub struct AudioEncoderConfig {
    /// Output codec.
    pub codec: AudioCodecType,
    /// Input/output sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u8,
    /// Target bitrate in kbps.
    pub bitrate_kbps: u32,
}

/// Errors produced by audio encode operations.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Audio codec not found in FFmpeg's registry.
    #[error("audio codec not found: {0}")]
    CodecNotFound(AudioCodecType),

    /// Failed to allocate codec context.
    #[error("failed to allocate audio codec context")]
    AllocContext,

    /// Failed to open codec.
    #[error("failed to open audio codec: FFmpeg error {0}")]
    OpenCodec(i32),

    /// Failed to allocate frame.
    #[error("failed to allocate audio frame")]
    AllocFrame,

    /// Failed to allocate frame buffer.
    #[error("failed to allocate audio frame buffer: FFmpeg error {0}")]
    AllocFrameBuffer(i32),

    /// Failed to send frame to encoder.
    #[error("failed to send audio frame to encoder: FFmpeg error {0}")]
    SendFrame(i32),

    /// Failed to receive encoded packet.
    #[error("failed to receive encoded audio packet: FFmpeg error {0}")]
    ReceivePacket(i32),

    /// Failed to allocate packet.
    #[error("failed to allocate audio packet")]
    AllocPacket,

    /// Invalid input parameters.
    #[error("invalid audio input: {0}")]
    InvalidInput(String),

    /// Audio decoder not found in FFmpeg's registry.
    #[error("audio decoder not found: {0}")]
    DecoderNotFound(AudioDecoderCodec),

    /// Failed to send packet to decoder.
    #[error("failed to send packet to audio decoder: FFmpeg error {0}")]
    SendPacket(i32),

    /// Failed to receive decoded frame.
    #[error("failed to receive decoded audio frame: FFmpeg error {0}")]
    ReceiveFrame(i32),

    /// No frame available yet (EAGAIN — need more input).
    #[error("no audio frame available yet (need more input data)")]
    NeedMoreInput,

    /// End of stream reached.
    #[error("audio decoder end of stream")]
    Eof,

    /// Failed to allocate / configure the resampler context.
    #[error("failed to allocate resampler: FFmpeg error {0}")]
    AllocResampler(i32),

    /// Failed to convert samples through the resampler.
    #[error("failed to convert audio samples: FFmpeg error {0}")]
    ResampleConvert(i32),
}

// ── Video encoder types ─────────────────────────────────────────────────

/// Encoder backend for H.264 / HEVC video compression.
///
/// The availability of each backend depends on the build configuration:
/// - `X264` requires the `video-encoder-x264` feature (GPL v2+).
/// - `X265` requires the `video-encoder-x265` feature (GPL v2+).
/// - `H264Nvenc` / `HevcNvenc` require the `video-encoder-nvenc` feature
///   and an NVIDIA GPU with a suitable driver.
/// - `H264Qsv` / `HevcQsv` require the `video-encoder-qsv` feature, an
///   Intel iGPU (or Arc dGPU), and the Intel media driver + libvpl
///   runtime on the host.
/// - `H264Vaapi` / `HevcVaapi` require the `video-encoder-vaapi` feature
///   and a working VAAPI driver (Mesa radeonsi on AMD, iHD on Intel) at
///   runtime. Linux only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoderCodec {
    /// libx264 → H.264 (Advanced Video Coding).
    X264,
    /// libx265 → HEVC (H.265).
    X265,
    /// NVENC H.264 hardware encoder.
    H264Nvenc,
    /// NVENC HEVC hardware encoder.
    HevcNvenc,
    /// Intel QuickSync (oneVPL) H.264 hardware encoder.
    H264Qsv,
    /// Intel QuickSync (oneVPL) HEVC hardware encoder.
    HevcQsv,
    /// VAAPI H.264 hardware encoder (Linux; AMD/Intel via libva).
    H264Vaapi,
    /// VAAPI HEVC hardware encoder (Linux; AMD/Intel via libva).
    HevcVaapi,
    /// Rockchip MPP (RKMPP) H.264 hardware encoder (ARM Rockchip SoCs;
    /// RK3568 / RK3588 / ...). 8-bit 4:2:0 only.
    H264Rkmpp,
    /// Rockchip MPP (RKMPP) HEVC hardware encoder (ARM Rockchip SoCs).
    /// 8-bit 4:2:0 only — the Rockchip VEPU has no 10-bit encode path.
    HevcRkmpp,
}

impl VideoEncoderCodec {
    /// The codec family produced on the wire, irrespective of backend.
    pub fn family(self) -> VideoCodec {
        match self {
            VideoEncoderCodec::X264
            | VideoEncoderCodec::H264Nvenc
            | VideoEncoderCodec::H264Qsv
            | VideoEncoderCodec::H264Vaapi
            | VideoEncoderCodec::H264Rkmpp => VideoCodec::H264,
            VideoEncoderCodec::X265
            | VideoEncoderCodec::HevcNvenc
            | VideoEncoderCodec::HevcQsv
            | VideoEncoderCodec::HevcVaapi
            | VideoEncoderCodec::HevcRkmpp => VideoCodec::Hevc,
        }
    }

    /// The backend whose [`Self::ffmpeg_name`] is `name`, or `None` for a
    /// name this enum does not carry. The inverse of `ffmpeg_name`, for
    /// callers (the host probes) that are handed FFmpeg's spelling.
    pub fn from_ffmpeg_name(name: &str) -> Option<Self> {
        Some(match name {
            "libx264" => VideoEncoderCodec::X264,
            "libx265" => VideoEncoderCodec::X265,
            "h264_nvenc" => VideoEncoderCodec::H264Nvenc,
            "hevc_nvenc" => VideoEncoderCodec::HevcNvenc,
            "h264_qsv" => VideoEncoderCodec::H264Qsv,
            "hevc_qsv" => VideoEncoderCodec::HevcQsv,
            "h264_vaapi" => VideoEncoderCodec::H264Vaapi,
            "hevc_vaapi" => VideoEncoderCodec::HevcVaapi,
            "h264_rkmpp" => VideoEncoderCodec::H264Rkmpp,
            "hevc_rkmpp" => VideoEncoderCodec::HevcRkmpp,
            _ => return None,
        })
    }

    /// Whether this backend can code an interlaced picture as fields
    /// (`VideoEncoderConfig::field_order`). A build-time property of the
    /// FFmpeg wrapper, not of the host:
    ///
    /// - `X264`: MBAFF (`AV_CODEC_FLAG_INTERLACED_DCT` → `b_interlaced`).
    /// - `H264Nvenc`: field mode (`NV_ENC_PARAMS_FRAME_FIELD_MODE_FIELD`).
    ///   The GPU still has to advertise `NV_ENC_CAPS_SUPPORT_FIELD_ENCODING`;
    ///   one that does not refuses the open with `ENOSYS`, so a caller that
    ///   must know before the first frame asks
    ///   `video_engine::probe_open_encoder_field_coding`.
    /// - `H264Qsv`: `MFX_PICSTRUCT_FIELD_TFF/BFF`. Platform dependent in the
    ///   same way.
    ///
    /// Every other backend returns `false` and `VideoEncoder::open` refuses
    /// a field order on it with
    /// [`VideoEncoderError::FieldCodingUnsupported`] — libx265 and the HEVC
    /// hardware encoders have no interlaced tool in FFmpeg's wrappers (HEVC
    /// carries interlace as field pictures plus SEI, which none of them
    /// produce), `h264_vaapi` and `h264_rkmpp` ignore the flag and would code
    /// progressive frames while the caller believed otherwise.
    pub fn supports_field_coding(self) -> bool {
        matches!(
            self,
            VideoEncoderCodec::X264 | VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::H264Qsv
        )
    }

    /// Whether `VideoEncoder::force_next_keyframe` makes this backend's next
    /// frame an IDR. A property of the FFmpeg wrapper, not of the host:
    ///
    /// - `X264`, `X265`, `H264Nvenc` / `HevcNvenc`, `H264Qsv` / `HevcQsv`:
    ///   yes, because `VideoEncoder::open` sets the wrapper's forced-IDR
    ///   option (`forced-idr`, `forced_idr` on QSV) and opens libx265
    ///   closed-GOP. Without them NVENC codes the forced frame as a non-IDR
    ///   intra picture and QSV as a non-IDR I frame, and libx265 as a non-IDR
    ///   I picture inside x265's `min-keyint` of the last keyframe and a CRA
    ///   (a keyframe with leading pictures) past it; with the option but
    ///   x265's default open GOP, a CRA either way. Up to video-engine
    ///   0.18.0, which set neither, that is what they did.
    /// - `H264Vaapi` / `HevcVaapi`: yes, with no option — the shared hardware
    ///   encode layer codes a forced intra request as an IDR.
    /// - `H264Rkmpp` / `HevcRkmpp`: **no**. FFmpeg's `rkmppenc.c` reads
    ///   neither the frame's picture type nor its key flag; forcing an IDR
    ///   there needs MPP's out-of-band `MPP_ENC_SET_IDR_FRAME` control, which
    ///   the wrapper does not expose. The request is a no-op and the stream
    ///   resyncs on the encoder's next GOP IDR.
    pub fn honours_forced_keyframe(self) -> bool {
        !matches!(
            self,
            VideoEncoderCodec::H264Rkmpp | VideoEncoderCodec::HevcRkmpp
        )
    }

    /// FFmpeg encoder name passed to `avcodec_find_encoder_by_name`.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            VideoEncoderCodec::X264 => "libx264",
            VideoEncoderCodec::X265 => "libx265",
            VideoEncoderCodec::H264Nvenc => "h264_nvenc",
            VideoEncoderCodec::HevcNvenc => "hevc_nvenc",
            VideoEncoderCodec::H264Qsv => "h264_qsv",
            VideoEncoderCodec::HevcQsv => "hevc_qsv",
            VideoEncoderCodec::H264Vaapi => "h264_vaapi",
            VideoEncoderCodec::HevcVaapi => "hevc_vaapi",
            VideoEncoderCodec::H264Rkmpp => "h264_rkmpp",
            VideoEncoderCodec::HevcRkmpp => "hevc_rkmpp",
        }
    }
}

impl std::fmt::Display for VideoEncoderCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.ffmpeg_name())
    }
}

/// Encoder speed / quality preset. Semantics mirror libx264/x265 presets.
///
/// **These names are NOT universally accepted.** An earlier version of this
/// doc claimed NVENC maps them internally — hardware says otherwise: NVENC's
/// named presets are only `slow` / `medium` / `fast` (plus `p1`–`p7`), and
/// handing it `ultrafast` makes `avcodec_open2` fail with `EINVAL (-22)`.
/// QSV rejects `ultrafast` / `superfast` likewise. Callers targeting a
/// hardware backend must map to a name it accepts first (bilbycast-edge does
/// this in `video_encode_util::sanitise_preset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoPreset {
    Ultrafast,
    Superfast,
    Veryfast,
    Faster,
    Fast,
    #[default]
    Medium,
    Slow,
    Slower,
    Veryslow,
}

impl VideoPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ultrafast => "ultrafast",
            Self::Superfast => "superfast",
            Self::Veryfast => "veryfast",
            Self::Faster => "faster",
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Slow => "slow",
            Self::Slower => "slower",
            Self::Veryslow => "veryslow",
        }
    }
}

/// H.264/HEVC profile target. `Auto` lets the encoder pick.
///
/// High10 / High422 / High444 enable 10-bit and higher-chroma profiles on
/// libx264 (compile-time profile gates in upstream libx264 — the vendored
/// build enables all three). `Main10` is the HEVC 10-bit distribution
/// profile; `Main422_10` and `Main422_10Intra` are the canonical HEVC
/// broadcast-contribution profiles (4:2:2 10-bit) — both libx265 and
/// hevc_vaapi accept the string spellings (`main422-10` /
/// `main422-10-intra`) through `av_dict_set("profile", ...)` at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoProfile {
    #[default]
    Auto,
    Baseline,
    Main,
    High,
    High10,
    High422,
    High444,
    Main10,
    Main422_10,
    Main422_10Intra,
}

impl VideoProfile {
    pub fn as_str(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Baseline => Some("baseline"),
            Self::Main => Some("main"),
            Self::High => Some("high"),
            Self::High10 => Some("high10"),
            Self::High422 => Some("high422"),
            Self::High444 => Some("high444"),
            Self::Main10 => Some("main10"),
            Self::Main422_10 => Some("main422-10"),
            Self::Main422_10Intra => Some("main422-10-intra"),
        }
    }
}

/// Chroma subsampling target for the encoder input plane set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoChroma {
    #[default]
    Yuv420,
    Yuv422,
    Yuv444,
}

impl VideoChroma {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yuv420 => "yuv420p",
            Self::Yuv422 => "yuv422p",
            Self::Yuv444 => "yuv444p",
        }
    }

    /// Chroma plane width given the luma width (rounded up for 4:2:x).
    pub fn chroma_width(self, width: u32) -> u32 {
        match self {
            Self::Yuv420 | Self::Yuv422 => width.div_ceil(2),
            Self::Yuv444 => width,
        }
    }

    /// Chroma plane height given the luma height (rounded up for 4:2:0).
    pub fn chroma_height(self, height: u32) -> u32 {
        match self {
            Self::Yuv420 => height.div_ceil(2),
            Self::Yuv422 | Self::Yuv444 => height,
        }
    }
}

/// Rate-control mode for the video encoder.
///
/// - `Vbr` (default): the encoder tracks `bitrate_kbps` on average but may
///   overshoot on complex scenes. Current legacy behaviour.
/// - `Cbr`: constant bitrate — the encoder is constrained to hit
///   `bitrate_kbps` as both min and max (sets HRD/VBV in x264/x265).
/// - `Crf`: constant rate factor (quality-targeted) — `bitrate_kbps` is
///   ignored; `crf` drives quantisation. x264/x265 map directly; NVENC
///   maps `crf` onto its `cq` constant-quality knob.
/// - `Abr`: average bitrate. Same effective behaviour as `Vbr` on
///   libx264/x265 (they alias these); explicit for operators who want
///   the ffmpeg nomenclature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoRateControl {
    #[default]
    Vbr,
    Cbr,
    Crf,
    Abr,
}

impl VideoRateControl {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vbr => "vbr",
            Self::Cbr => "cbr",
            Self::Crf => "crf",
            Self::Abr => "abr",
        }
    }
}

/// Field order of an interlaced encode. Set on
/// [`VideoEncoderConfig::field_order`]; `None` there means progressive, the
/// historical behaviour.
///
/// "Top field first" is the temporal order of the two fields woven into one
/// frame (`AV_FRAME_FLAG_TOP_FIELD_FIRST` on a decoded frame; 1080i50 is
/// almost always TFF, NTSC-derived SD commonly BFF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFieldOrder {
    /// Top field first (`AV_FIELD_TT`).
    Tff,
    /// Bottom field first (`AV_FIELD_BB`).
    Bff,
}

impl VideoFieldOrder {
    /// `Tff` when `top_field_first`, else `Bff` — the mapping from a decoded
    /// frame's `top_field_first()` flag.
    pub fn from_top_field_first(top_field_first: bool) -> Self {
        if top_field_first {
            VideoFieldOrder::Tff
        } else {
            VideoFieldOrder::Bff
        }
    }

    /// Whether the top field is temporally first.
    pub fn is_top_field_first(self) -> bool {
        self == VideoFieldOrder::Tff
    }
}

/// Configuration for a single video encoder instance.
#[derive(Debug, Clone)]
pub struct VideoEncoderConfig {
    /// Which backend to use. Must match a compiled-in feature flag.
    pub codec: VideoEncoderCodec,
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Frame rate numerator (e.g. 30000 for 29.97 fps).
    pub fps_num: u32,
    /// Frame rate denominator (e.g. 1001 for 29.97 fps).
    pub fps_den: u32,
    /// Timebase of the `pts` values the caller will pass to `encode_frame`,
    /// as `num / den` seconds per tick. **`0 / 0` (the default) derives
    /// `1 / fps`** — one tick per frame, the historical contract used by the
    /// transcode call sites that feed a frame counter.
    ///
    /// Callers whose timestamps are natively 90 kHz (MPEG-TS ingest paths:
    /// SDI, ST 2110-20/-23) must set `1 / 90000` instead. Feeding 90 kHz
    /// ticks into a `1 / fps` timebase tells the encoder's rate control that
    /// frames are minutes apart; libx264's VBV then overflows internally and
    /// **segfaults** (observed: `movups` through a wild pointer ~2 GiB from
    /// the frame buffer, ~1 lookahead-depth of frames after open). This is
    /// unguardable from our side of the FFI, so getting the declared
    /// timebase right is load-bearing, not cosmetic.
    ///
    /// The encoder's `framerate` is always declared from `fps_num / fps_den`
    /// regardless, so rate control knows the true frame cadence either way.
    pub time_base_num: u32,
    /// See [`Self::time_base_num`].
    pub time_base_den: u32,
    /// Target average bitrate in kbps. Ignored in `Crf` rate-control mode.
    pub bitrate_kbps: u32,
    /// Maximum bitrate cap in kbps for VBR (`rc_max_rate`). `0` means
    /// unset — let the encoder choose. Used as CBR bound when
    /// `rate_control == Cbr`.
    pub max_bitrate_kbps: u32,
    /// Keyframe interval (GOP size) in frames.
    pub gop_size: u32,
    /// Speed / quality preset.
    pub preset: VideoPreset,
    /// Profile target.
    pub profile: VideoProfile,
    /// Chroma subsampling for the encoder's input planes. Default 4:2:0.
    pub chroma: VideoChroma,
    /// Sample bit depth — 8 or 10. Values other than 8/10 are rejected.
    pub bit_depth: u8,
    /// Rate-control mode.
    pub rate_control: VideoRateControl,
    /// Quality target for `Crf` / NVENC constant-quality modes (0–51; lower
    /// is better; typical broadcast range is 18–28). Ignored in other RC
    /// modes.
    pub crf: u8,
    /// Number of consecutive B-frames. `0` disables B-frames (current
    /// default — preserves legacy behaviour for callers that don't set it).
    pub max_b_frames: u8,
    /// Reference frames. `0` means let the encoder default.
    pub refs: u8,
    /// Encoder `tune` hint — e.g. `zerolatency` (default), `film`,
    /// `animation`, `grain`, `fastdecode`. Empty string means "unset" and
    /// the encoder picks its own default.
    pub tune: String,
    /// Codec level as a string (e.g. `4.0`, `5.1`). Empty string means
    /// "let the encoder choose".
    pub level: String,
    /// Colour primaries tag (e.g. `bt709`, `bt2020`). Empty = unset.
    pub color_primaries: String,
    /// Transfer characteristics (e.g. `bt709`, `smpte2084`, `arib-std-b67`).
    /// Empty = unset.
    pub color_transfer: String,
    /// Matrix coefficients (e.g. `bt709`, `bt2020nc`). Empty = unset.
    pub color_matrix: String,
    /// Colour range: `tv` (limited) or `pc` (full). Empty = unset (encoder
    /// default, typically TV).
    pub color_range: String,
    /// Emit SPS/PPS (or VPS/SPS/PPS) as a separate extradata blob
    /// instead of inside the bitstream. Required for RTP / RTMP / MP4.
    pub global_header: bool,
    /// HW-encoder pipeline depth — how many frames may be in flight
    /// inside the encoder before a sync is forced. `0` or `1` =
    /// synchronous one-frame-in / one-frame-out (the live-transcode
    /// default: one frame of output latency, audio and video emission
    /// stay locked). Values > 1 enable pipelined submission — currently
    /// honoured by the **QSV** backends only: the GPU encodes frame N
    /// while frames N+1.. are being submitted, which is the difference
    /// between ~30 fps (per-frame sync) and wire rate on 2160p50
    /// ingest. Output PTS values pass through unchanged, so the cost is
    /// `async_depth` frames of latency, not A/V skew. Clamped to 16 at
    /// open; other backends ignore the field.
    pub async_depth: u32,
    /// Code interlaced pictures as fields, in this order. `None` (the
    /// default) is progressive frame coding — the historical behaviour, and
    /// what every existing caller gets.
    ///
    /// `Some(_)` sets `AV_CODEC_FLAG_INTERLACED_DCT | AV_CODEC_FLAG_INTERLACED_ME`
    /// and `AVCodecContext.field_order` before open and stamps
    /// `AV_FRAME_FLAG_INTERLACED` (+ `TOP_FIELD_FIRST` for `Tff`) on every
    /// frame handed to the encoder, which is what libx264 (MBAFF, with
    /// `pic_struct` in the picture-timing SEI), `h264_nvenc` (field mode) and
    /// `h264_qsv` (`MFX_PICSTRUCT_FIELD_*`) read. Only those three backends
    /// can do it ([`VideoEncoderCodec::supports_field_coding`]); on any other
    /// the open fails with [`VideoEncoderError::FieldCodingUnsupported`], so a
    /// resolver chain falls through to one that can rather than silently
    /// coding progressive. The frames must carry both fields woven, at the
    /// frame (not field) rate — never scale a woven frame vertically first.
    pub field_order: Option<VideoFieldOrder>,
    /// Sample (pixel) aspect ratio signalled in the VUI, as `(num, den)`.
    /// `None` (the default) leaves `AVCodecContext.sample_aspect_ratio` at
    /// libavcodec's "unspecified" `0/1` — the historical behaviour, under
    /// which a receiver assumes square pixels. Anamorphic sources (SD 16:9 at
    /// 720x576 is 64:45; 704x480 4:3 is 10:11) need it or they display
    /// squeezed. Both terms must be non-zero; the pair is reduced before it
    /// reaches the encoder.
    pub sample_aspect_ratio: Option<(u32, u32)>,
}

impl Default for VideoEncoderConfig {
    fn default() -> Self {
        Self {
            codec: VideoEncoderCodec::X264,
            width: 1280,
            height: 720,
            fps_num: 30,
            fps_den: 1,
            time_base_num: 0,
            time_base_den: 0,
            bitrate_kbps: 4000,
            max_bitrate_kbps: 0,
            gop_size: 60,
            preset: VideoPreset::default(),
            profile: VideoProfile::default(),
            chroma: VideoChroma::default(),
            bit_depth: 8,
            rate_control: VideoRateControl::default(),
            crf: 23,
            max_b_frames: 0,
            refs: 0,
            tune: "zerolatency".to_string(),
            level: String::new(),
            color_primaries: String::new(),
            color_transfer: String::new(),
            color_matrix: String::new(),
            color_range: String::new(),
            global_header: true,
            async_depth: 0,
            field_order: None,
            sample_aspect_ratio: None,
        }
    }
}

/// One encoded video frame emitted by a [`VideoEncoder`].
#[derive(Debug, Clone)]
pub struct EncodedVideoFrame {
    /// Compressed bitstream (Annex B NALUs for H.264/HEVC).
    pub data: Vec<u8>,
    /// Presentation timestamp in the encoder time base (1 / (fps_num)).
    pub pts: i64,
    /// Decode timestamp in the same time base (may equal `pts` when
    /// there are no B-frames).
    pub dts: i64,
    /// True if this frame is an IDR / keyframe.
    pub keyframe: bool,
}

/// Errors produced by a video encoder.
#[derive(Debug, Error)]
pub enum VideoEncoderError {
    #[error("encoder not compiled in: {0}. Rebuild with the matching feature flag.")]
    EncoderDisabled(VideoEncoderCodec),
    #[error("encoder not found in FFmpeg: {0}")]
    EncoderNotFound(VideoEncoderCodec),
    #[error("failed to allocate encoder context")]
    AllocContext,
    #[error("failed to allocate frame")]
    AllocFrame,
    #[error("failed to allocate frame buffer: FFmpeg error {0}")]
    AllocFrameBuffer(i32),
    #[error("failed to allocate packet")]
    AllocPacket,
    #[error("failed to open encoder: FFmpeg error {0}")]
    OpenCodec(i32),
    #[error("failed to send frame to encoder: FFmpeg error {0}")]
    SendFrame(i32),
    #[error("failed to receive encoded packet: FFmpeg error {0}")]
    ReceivePacket(i32),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// `VideoEncoderConfig::field_order` was set on a backend that cannot
    /// code fields ([`VideoEncoderCodec::supports_field_coding`] is `false`).
    /// Returned before any FFmpeg call, so a resolver chain can fall through
    /// to the next candidate — or, when none can, re-open progressive.
    #[error("{0} cannot code interlaced (field) pictures; use libx264, h264_nvenc or h264_qsv, or encode progressive")]
    FieldCodingUnsupported(VideoEncoderCodec),
}

// ── Video error types ──────────────────────────────────────────────────

/// Errors produced by video decode, scale, and encode operations.
#[derive(Debug, Error)]
pub enum VideoError {
    /// Codec not found in FFmpeg's registry.
    #[error("video codec not found: {0}")]
    CodecNotFound(VideoCodec),

    /// Failed to allocate codec context.
    #[error("failed to allocate codec context")]
    AllocContext,

    /// Failed to open codec.
    #[error("failed to open codec: FFmpeg error {0}")]
    OpenCodec(i32),

    /// Failed to send packet to decoder.
    #[error("failed to send packet to decoder: FFmpeg error {0}")]
    SendPacket(i32),

    /// Failed to receive decoded frame.
    #[error("failed to receive decoded frame: FFmpeg error {0}")]
    ReceiveFrame(i32),

    /// No frame available (EAGAIN — need more input).
    #[error("no frame available yet (need more input data)")]
    NeedMoreInput,

    /// End of stream reached.
    #[error("end of stream")]
    Eof,

    /// Failed to allocate scaler context.
    #[error("failed to allocate scaler context")]
    AllocScaler,

    /// Failed to allocate frame.
    #[error("failed to allocate frame")]
    AllocFrame,

    /// Failed to allocate frame buffer.
    #[error("failed to allocate frame buffer: FFmpeg error {0}")]
    AllocFrameBuffer(i32),

    /// Failed to encode JPEG.
    #[error("failed to encode JPEG: FFmpeg error {0}")]
    JpegEncode(i32),

    /// No keyframe found in input data.
    #[error("no keyframe (IDR) found in input data")]
    NoKeyframe,

    /// Input data is empty or invalid.
    #[error("empty or invalid input data")]
    EmptyInput,

    /// Failed to allocate packet.
    #[error("failed to allocate packet")]
    AllocPacket,

    /// Caller passed an argument that doesn't match the configured scaler
    /// (e.g. a packed-RGB API used with a planar destination, or a
    /// destination buffer too small for the configured output size).
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),

    /// `av_hwdevice_ctx_create` failed for the requested HW device type
    /// (typical: VAAPI render node missing, driver not loaded, or running
    /// user lacks `/dev/dri/renderD128` access). The negative integer is
    /// the FFmpeg AVERROR.
    #[error("failed to create HW device context: FFmpeg error {0}")]
    HwDeviceCreate(i32),

    /// `av_hwframe_ctx_alloc` / `_init` failed inside the `get_format`
    /// callback or after first decoded frame.
    #[error("failed to initialise HW frames context: FFmpeg error {0}")]
    HwFramesInit(i32),

    /// `av_hwframe_map` (e.g. VAAPI surface → DRM PRIME export) failed.
    /// Common causes: source frame is not on the expected HW device,
    /// destination format is unsupported, or the libva build doesn't
    /// expose `vaExportSurfaceHandle` (libva < 1.1).
    #[error("failed to map HW frame: FFmpeg error {0}")]
    HwFrameMap(i32),

    /// Caller asked for DRM PRIME mapping but the source frame isn't on
    /// the VAAPI HW device (e.g. CPU-decoded frame, or the decoder
    /// silently downloaded the surface to system memory).
    #[error("HW frame not on VAAPI device — no DRM PRIME surface to map")]
    HwFrameNotOnDevice,

    /// The HW frames context declares a `sw_format` that cannot back a
    /// sysmem download. Distinct from [`Self::HwFrameMap`] because it is
    /// a *permanent* property of the stream + backend, not a transient
    /// transfer failure: retrying per frame will never succeed, so the
    /// caller should demote to CPU decode once rather than erroring
    /// forever.
    ///
    /// Seen on RKMPP with 10-bit input: `rkmppdec.c` sets
    /// `sw_format = AV_PIX_FMT_NV12` only for `DRM_FORMAT_NV12`, so any
    /// 10-bit stream leaves it `AV_PIX_FMT_NONE`, and the DRM hwcontext's
    /// `transfer_get_formats` hands that straight back as the only
    /// candidate destination format.
    #[error("HW frames context has no downloadable sw_format (backend/bit-depth unsupported for sysmem transfer)")]
    UnsupportedHwFormat,

    /// The `get_format` callback ran but couldn't find `AV_PIX_FMT_VAAPI`
    /// in the codec's advertised format list — typical of a vendored
    /// FFmpeg without VAAPI compiled in for this codec, or the bitstream
    /// profile being unsupported by the VAAPI driver (e.g. HEVC 4:2:2
    /// 12-bit on iHD, which only supports 4:2:0/4:2:2 10-bit).
    #[error("VAAPI pixel format not advertised by the decoder")]
    HwFormatUnavailable,
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_ENCODERS: [VideoEncoderCodec; 10] = [
        VideoEncoderCodec::X264,
        VideoEncoderCodec::X265,
        VideoEncoderCodec::H264Nvenc,
        VideoEncoderCodec::HevcNvenc,
        VideoEncoderCodec::H264Qsv,
        VideoEncoderCodec::HevcQsv,
        VideoEncoderCodec::H264Vaapi,
        VideoEncoderCodec::HevcVaapi,
        VideoEncoderCodec::H264Rkmpp,
        VideoEncoderCodec::HevcRkmpp,
    ];

    #[test]
    fn from_ffmpeg_name_inverts_ffmpeg_name() {
        for codec in ALL_ENCODERS {
            assert_eq!(
                VideoEncoderCodec::from_ffmpeg_name(codec.ffmpeg_name()),
                Some(codec)
            );
        }
        assert_eq!(VideoEncoderCodec::from_ffmpeg_name("mjpeg"), None);
    }

    #[test]
    fn field_coding_is_h264_on_x264_nvenc_qsv_only() {
        // The three H.264 wrappers FFmpeg gives an interlaced tool: MBAFF on
        // libx264, field mode on NVENC, MFX_PICSTRUCT_FIELD_* on QSV. VAAPI
        // and RKMPP ignore AV_CODEC_FLAG_INTERLACED_DCT, and no HEVC wrapper
        // produces field pictures — claiming support there would code
        // progressive while the caller believed otherwise.
        let capable: Vec<_> = ALL_ENCODERS
            .into_iter()
            .filter(|c| c.supports_field_coding())
            .collect();
        assert_eq!(
            capable,
            vec![
                VideoEncoderCodec::X264,
                VideoEncoderCodec::H264Nvenc,
                VideoEncoderCodec::H264Qsv
            ]
        );
        assert!(capable.iter().all(|c| c.family() == VideoCodec::H264));
    }

    #[test]
    fn only_rkmpp_ignores_a_forced_keyframe() {
        // rkmppenc.c has no input-side forced-IDR path; every other wrapper
        // codes a forced frame as an IDR once `VideoEncoder::open` has set
        // its option (VAAPI needs none). A backend wrongly listed here would
        // have callers (a WebRTC PLI, an input switch) wait out a GOP.
        let ignoring: Vec<_> = ALL_ENCODERS
            .into_iter()
            .filter(|c| !c.honours_forced_keyframe())
            .collect();
        assert_eq!(
            ignoring,
            vec![VideoEncoderCodec::H264Rkmpp, VideoEncoderCodec::HevcRkmpp]
        );
    }

    #[test]
    fn defaults_keep_progressive_and_unspecified_sar() {
        // Existing callers build configs with `..Default::default()` (or the
        // edge's literal); neither new field may change what they encode.
        let cfg = VideoEncoderConfig::default();
        assert_eq!(cfg.field_order, None);
        assert_eq!(cfg.sample_aspect_ratio, None);
    }

    #[test]
    fn field_order_from_top_field_first() {
        assert_eq!(VideoFieldOrder::from_top_field_first(true), VideoFieldOrder::Tff);
        assert_eq!(VideoFieldOrder::from_top_field_first(false), VideoFieldOrder::Bff);
        assert!(VideoFieldOrder::Tff.is_top_field_first());
        assert!(!VideoFieldOrder::Bff.is_top_field_first());
    }
}
