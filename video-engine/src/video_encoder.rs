// Copyright (c) 2026 Softside Tech Pty Ltd. All rights reserved.
// SPDX-License-Identifier: MPL-2.0

//! Safe video encoder wrapping FFmpeg's `avcodec_*` API.
//!
//! Supports H.264 (libx264) and HEVC (libx265) via opt-in Cargo features
//! (`video-encoder-x264`, `video-encoder-x265`) — both of which pull in
//! GPL-licensed libraries and flip the whole FFmpeg build to GPL v2+.
//! NVENC hardware encoders (`video-encoder-nvenc`) and Intel QuickSync
//! hardware encoders (`video-encoder-qsv`, via Intel oneVPL) are also
//! available as opt-ins — both LGPL-clean at the FFmpeg layer.
//!
//! Input: planar YUV 4:2:0 (8-bit) frames with explicit strides (i.e. the
//! byte layout produced by `VideoDecoder` after a pass through
//! `VideoScaler` to `YUV420P`). The encoder expects callers to deal with
//! colorspace / bit-depth alignment themselves.
//!
//! Interlaced sources are coded as fields when
//! `VideoEncoderConfig::field_order` is set (libx264 MBAFF, h264_nvenc field
//! mode, h264_qsv field pictures — no other backend); the frames handed in are
//! then two fields woven together at the frame rate. Otherwise every frame is
//! coded progressive, whatever it holds.
//!
//! Output: [`EncodedVideoFrame`] values carrying Annex-B NAL units, with
//! PTS / DTS / keyframe markers. The encoder's `extradata()` holds the
//! out-of-band SPS/PPS (or VPS/SPS/PPS for HEVC) when
//! `VideoEncoderConfig::global_header` is `true`.
//!
//! # Thread Safety
//!
//! `VideoEncoder` is `Send` but not `Sync`. Each instance owns its
//! `AVCodecContext`, frame, and packet buffers and requires `&mut self`
//! for `encode_frame` / `flush`.

use libffmpeg_video_sys::*;
use video_codec::{
    EncodedVideoFrame, VideoChroma, VideoEncoderCodec, VideoEncoderConfig, VideoEncoderError,
    VideoFieldOrder, VideoRateControl,
};

use crate::vaapi::VaapiDevice;

/// Safe video encoder wrapping FFmpeg's AVCodecContext.
pub struct VideoEncoder {
    ctx: *mut AVCodecContext,
    /// Encoder-input AVFrame.
    ///
    /// * **SW backends** (libx264 / libx265 / NVENC / QSV): pre-allocated
    ///   at open time with the negotiated `pix_fmt`; planes are copied in
    ///   per `encode_frame` call.
    /// * **VAAPI backend**: allocated empty at open time. Per call we
    ///   `av_frame_unref` to release the prior surface (the encoder
    ///   internally retains its own reference for any frames still
    ///   in-flight in the reorder queue), then `av_hwframe_get_buffer`
    ///   pulls a fresh VAAPI surface from `hw_frames_ref`'s pool, which
    ///   `av_hwframe_transfer_data` populates from `sw_frame`.
    frame: *mut AVFrame,
    packet: *mut AVPacket,
    codec: VideoEncoderCodec,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    chroma: VideoChroma,
    bit_depth: u8,
    frame_count: i64,
    extradata: Option<Vec<u8>>,
    /// When set, the next [`encode_frame`](Self::encode_frame) call marks
    /// its `AVFrame.pict_type = AV_PICTURE_TYPE_I`, which every backend but
    /// RKMPP codes as an IDR (see [`Self::force_next_keyframe`]). Cleared
    /// automatically once consumed.
    force_idr_next: bool,
    /// VAAPI hwdevice for `H264Vaapi` / `HevcVaapi` opens; `None` for
    /// every other backend. Held alongside the codec context so the
    /// `AVHWDeviceContext` outlives any encoder-internal references.
    /// Drop order: the `VideoEncoder`'s `ctx` field is dropped first
    /// (declaration order), which unrefs `hw_device_ctx` and
    /// `hw_frames_ctx`, then the `VaapiDevice` Arc here drops the last
    /// owning ref to the `AVBufferRef`.
    #[allow(dead_code)]
    vaapi_device: Option<VaapiDevice>,
    /// VAAPI `hw_frames_ctx` (`AVBufferRef*`). Null for non-VAAPI
    /// backends. The codec context owns its own bumped reference via
    /// the `hw_frames_ctx` field; this one keeps a parallel ref so we
    /// can `av_hwframe_get_buffer` per encode call.
    hw_frames_ref: *mut AVBufferRef,
    /// Sysmem source `AVFrame` for the VAAPI upload path. Carries
    /// NV12-packed Y + interleaved-UV data assembled per-call from the
    /// caller's planar Y/U/V buffers, then handed to
    /// `av_hwframe_transfer_data` to populate the VAAPI surface. Null
    /// for non-VAAPI backends.
    sw_frame: *mut AVFrame,
    /// QSV pipelined-submission input-frame ring. Empty for non-QSV
    /// backends and for QSV at `async_depth <= 1` (synchronous mode,
    /// which keeps reusing `self.frame`).
    ///
    /// Forward-proofing, not load-bearing in the vendored n9.0.3:
    /// qsvenc's zero-copy submit branch (`av_frame_replace`,
    /// qsvenc.c) is gated on `data[1] - data[0] ==
    /// linesize[0] * FFALIGN(height, height_align)`, which frames from
    /// `av_frame_get_buffer` can never satisfy (libavutil inserts
    /// 32-byte inter-plane padding), and the flagship heights (1080,
    /// 2160) independently fail `height_align` — so qsvenc copies every
    /// submission into its own continuous buffer and holds no reference
    /// to ours. A single reused frame would therefore be safe *today*.
    /// The copy gate is FFmpeg-internal, though, and a vendored bump
    /// could make the zero-copy branch reachable, at which point a
    /// reused frame is overwritten while the GPU still reads it — the
    /// ring (`async_depth + 2` slots, strictly more than the encoder
    /// can hold in flight) plus the per-slot writability re-arm in
    /// `encode_frame_qsv` make that future safe and allocation-free.
    qsv_ring: Vec<*mut AVFrame>,
    /// Next `qsv_ring` slot to pack into.
    qsv_ring_idx: usize,
    /// Field order stamped on every submitted frame, when the encoder was
    /// opened for field coding (`VideoEncoderConfig::field_order`). `None`
    /// = progressive; the per-frame interlace flags are then cleared.
    field_order: Option<VideoFieldOrder>,
    /// Sample aspect ratio signalled in the VUI, reduced. `None` =
    /// unspecified.
    sample_aspect_ratio: Option<(u32, u32)>,
}

/// Greatest common divisor, for reducing a sample aspect ratio.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Validate and reduce `VideoEncoderConfig::sample_aspect_ratio`. Both terms
/// must be non-zero and, reduced, fit the 16-bit `sar_width` / `sar_height`
/// of the H.264 / HEVC VUI.
fn reduce_sar(num: u32, den: u32) -> Result<(u32, u32), VideoEncoderError> {
    if num == 0 || den == 0 {
        return Err(VideoEncoderError::InvalidInput(format!(
            "sample_aspect_ratio {num}:{den} has a zero term (leave it unset for 'unspecified')"
        )));
    }
    let g = gcd(num as u64, den as u64);
    let (n, d) = ((num as u64 / g) as u32, (den as u64 / g) as u32);
    if n > 65_535 || d > 65_535 {
        return Err(VideoEncoderError::InvalidInput(format!(
            "sample_aspect_ratio {num}:{den} reduces to {n}:{d}, which does not fit the 16-bit VUI fields"
        )));
    }
    Ok((n, d))
}

/// Whether `codec`'s libavcodec wrapper re-signals a sample aspect ratio
/// changed after open ([`VideoEncoder::set_sample_aspect_ratio`]): libx264
/// only.
fn follows_sample_aspect_ratio(codec: VideoEncoderCodec) -> bool {
    matches!(codec, VideoEncoderCodec::X264)
}

/// Mark `frame` as progressive, or as interlaced in `order`: the
/// `AV_FRAME_FLAG_INTERLACED` / `AV_FRAME_FLAG_TOP_FIELD_FIRST` bits libx264
/// (`b_tff`, re-read per frame), h264_nvenc (`pictureStruct`) and h264_qsv
/// (`PicStruct`) read. Other flag bits are left alone.
unsafe fn stamp_field_flags(frame: *mut AVFrame, order: Option<VideoFieldOrder>) {
    let mask = (AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST) as i32;
    (*frame).flags &= !mask;
    if let Some(order) = order {
        (*frame).flags |= AV_FRAME_FLAG_INTERLACED as i32;
        if order.is_top_field_first() {
            (*frame).flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST as i32;
        }
    }
}

/// Resolve `(chroma, bit_depth)` to an FFmpeg `AVPixelFormat`. Returns
/// `Err(InvalidInput)` for unsupported combinations (e.g. 12-bit) so the
/// caller surfaces a clear error instead of passing garbage to libav.
fn resolve_pix_fmt(
    chroma: VideoChroma,
    bit_depth: u8,
) -> Result<AVPixelFormat, VideoEncoderError> {
    Ok(match (chroma, bit_depth) {
        (VideoChroma::Yuv420, 8) => AVPixelFormat_AV_PIX_FMT_YUV420P,
        (VideoChroma::Yuv422, 8) => AVPixelFormat_AV_PIX_FMT_YUV422P,
        (VideoChroma::Yuv444, 8) => AVPixelFormat_AV_PIX_FMT_YUV444P,
        (VideoChroma::Yuv420, 10) => AVPixelFormat_AV_PIX_FMT_YUV420P10LE,
        (VideoChroma::Yuv422, 10) => AVPixelFormat_AV_PIX_FMT_YUV422P10LE,
        (VideoChroma::Yuv444, 10) => AVPixelFormat_AV_PIX_FMT_YUV444P10LE,
        (c, bd) => {
            return Err(VideoEncoderError::InvalidInput(format!(
                "unsupported chroma/bit_depth combination: {} at {}-bit (supported: 8 or 10)",
                c.as_str(),
                bd,
            )));
        }
    })
}

/// Bytes per luma/chroma sample for a given bit depth (8 → 1, 10 → 2).
fn bytes_per_sample(bit_depth: u8) -> usize {
    if bit_depth > 8 { 2 } else { 1 }
}

/// Pick the VAAPI surface layout (`hw_frames_ctx.sw_format`) for the
/// caller's chroma + bit-depth. Restricted to the four broadcast
/// contribution combinations the encoder accepts; 4:4:4 (NV24) and
/// non-8/non-10 bit depths are rejected at the top of `open()` before
/// we get here. Not feature-gated — the function body only references
/// pixel-format constants the bindgen pass always exposes; the call
/// sites in `open()` are reachable only when the VAAPI codec branch
/// passed the feature gate, so non-VAAPI builds compile this as
/// dead code.
/// Translate an operator-facing profile string into the form the given
/// FFmpeg backend understands.
///
/// libx264 / libx265 keep their own profile tables — their FFmpeg wrappers
/// route the option through `x264_param_apply_profile` /
/// `x265_param_apply_profile` and the broadcast contribution spellings
/// (`high422`, `main422-10`, `main422-10-intra`, …) round-trip fine.
///
/// The HW backends (`hevc_vaapi`, `hevc_qsv`, `hevc_nvenc`) and the
/// generic H.264 path use libavcodec's `ff_hevc_profiles` /
/// `ff_h264_profiles` tables — which use FFmpeg's canonical names. So we
/// translate the well-known x264 / x265 spellings into those.
///
/// Returns the input verbatim when no translation is needed (every code
/// path that does not match a known x264 / x265 alias preserves the
/// operator's string, including future profile names we do not know
/// about yet).
///
/// `None` means "send no `profile` option to this backend at all". Only
/// RKMPP produces it — see the note on that arm.
fn translate_profile_for_backend(codec: VideoEncoderCodec, profile: &str) -> Option<&str> {
    // x264 / x265 backends route through their own param-apply machinery —
    // pass through verbatim. Same for any non-HW backend we add in the
    // future that the operator-facing names are written against.
    if matches!(codec, VideoEncoderCodec::X264 | VideoEncoderCodec::X265) {
        return Some(profile);
    }
    // RKMPP is the exception among the HW backends: `rkmpp_options` in
    // libavcodec/rkmppenc.c declares only `rc`, so `profile` falls through
    // to AVCodecContext's *generic* one — an AV_OPT_TYPE_INT whose only
    // named constants are `unknown` and `main10` (libavcodec/options_table.h).
    // Every other spelling reaches libavutil's expression evaluator and is
    // rejected outright — `Unable to parse "profile" option value "high"`,
    // then EINVAL out of `avcodec_open2`. The operator sees a flow that will
    // not start and no indication which option was at fault. Map to the
    // profile_idc values the integer option wants.
    //
    // A spelling the table does not carry is **dropped, not passed through**:
    // passing it reproduces exactly that EINVAL, and it names something this
    // encoder cannot produce anyway — `open()` has already refused every
    // chroma and bit depth other than 4:2:0 8-bit.
    //
    // Worth knowing before extending the table: on the vendored FFmpeg
    // (n9.0.3) the value never reaches the encoder. `rkmpp_init_encoder`
    // neither reads `avctx->profile` nor sets `h264:profile` on the
    // `MppEncCfg`, so MPP encodes at its own default whatever is asked for.
    // The mapping is here to keep `avcodec_open2` from failing, and to be
    // right on the day the wrapper starts reading it.
    if matches!(codec, VideoEncoderCodec::H264Rkmpp) {
        return match profile {
            "baseline" => Some("66"),
            "main" => Some("77"),
            "high" => Some("100"),
            // high10 / high422 / high444 name a 10-bit or 4:2:2 / 4:4:4
            // bitstream; the RK3568 / RK3588 VEPU has neither.
            _ => None,
        };
    }
    if matches!(codec, VideoEncoderCodec::HevcRkmpp) {
        return match profile {
            "main" => Some("1"),
            // `main10` is the one spelling the generic option already
            // accepted on its own (AV_PROFILE_HEVC_MAIN_10 == 2), so a
            // config carrying it starts today and must keep starting —
            // the VEPU encodes it 8-bit either way.
            "main10" => Some("2"),
            _ => None,
        };
    }

    // libavcodec HEVC backends: `ff_hevc_profiles` canonical names.
    // 4:2:2 10-bit is encoded under FF_PROFILE_HEVC_REXT → "Rext".
    // The intra-only variant is signalled by the bitstream constraint
    // flag, not a separate profile_id — the same "Rext" entry covers it.
    Some(match profile {
        "main422-10" | "main422-10-intra" => "rext",
        // libx264 4:2:2 8-bit profile maps to FF_PROFILE_H264_HIGH_422.
        // The generic AVOption name is "High 4:2:2", but operators write
        // it as "high422" everywhere in the bilbycast schema.
        "high422" => "high422",
        // libx264 4:4:4 8-bit → FF_PROFILE_H264_HIGH_444_PREDICTIVE.
        "high444" => "high444",
        // Everything else (Main, Main10, baseline, main, high, high10, …)
        // already matches the canonical name and round-trips through
        // av_dict_set without remapping.
        other => other,
    })
}

/// The private option that makes `codec`'s FFmpeg wrapper code a frame
/// submitted with `pict_type = AV_PICTURE_TYPE_I` — what
/// [`VideoEncoder::force_next_keyframe`] arms — as an IDR. `open()` sets it
/// to `1`. Every one of them defaults to `0` in the vendored n9.0.3, and
/// what a forced frame becomes without it:
///
/// - `h264_nvenc` / `hevc_nvenc` (`forced-idr`, `nvenc.c`):
///   `NV_ENC_PIC_FLAG_FORCEINTRA`, a non-IDR intra picture without
///   `AV_PKT_FLAG_KEY` (measured on a GTX 1080 Ti: 1 keyframe in 75 forced
///   frames).
/// - `h264_qsv` / `hevc_qsv` (`forced_idr`, `qsvenc.c`): `MFX_FRAMETYPE_I`
///   without `MFX_FRAMETYPE_IDR` — measured on an Arrow Lake iGPU, a non-IDR
///   slice (H.264 type 1, HEVC `TRAIL`) with no `AV_PKT_FLAG_KEY`.
/// - `libx265` (`forced-idr`): `X265_TYPE_I`, which x265 codes as an I slice
///   in a `TRAIL` picture with no `AV_PKT_FLAG_KEY` inside `min-keyint` of
///   the last keyframe (x265's default: min(fps, GOP / 10) frames), and past
///   it, under x265's default open GOP, as a CRA (NAL type 21, flagged a
///   keyframe, with leading pictures). The option alone is not enough: under
///   that open GOP every keyframe after the first is written as a CRA, a
///   forced IDR included, so `open()` also closes the GOP
///   (`AV_CODEC_FLAG_CLOSED_GOP`) for libx265.
/// - `libx264` (`forced-idr`): `X264_TYPE_KEYFRAME`, which x264 writes as an
///   IDR only under a closed GOP. FFmpeg's libx264 defaults to one (`+cgop`
///   in its codec defaults), so this changes nothing today; it is set so the
///   guarantee does not rest on that default.
///
/// `None` for VAAPI, whose shared hardware-encode layer (`hw_base_encode.c`)
/// codes every `pict_type = I` request as an IDR with no option, and for
/// RKMPP, which reads neither the picture type nor the key flag
/// (`VideoEncoderCodec::honours_forced_keyframe`).
fn forced_idr_option(codec: VideoEncoderCodec) -> Option<&'static str> {
    match codec {
        VideoEncoderCodec::X264
        | VideoEncoderCodec::X265
        | VideoEncoderCodec::H264Nvenc
        | VideoEncoderCodec::HevcNvenc => Some("forced-idr"),
        VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv => Some("forced_idr"),
        VideoEncoderCodec::H264Vaapi
        | VideoEncoderCodec::HevcVaapi
        | VideoEncoderCodec::H264Rkmpp
        | VideoEncoderCodec::HevcRkmpp => None,
    }
}

fn vaapi_sw_format_for(chroma: VideoChroma, bit_depth: u8) -> AVPixelFormat {
    match (chroma, bit_depth) {
        (VideoChroma::Yuv420, 8) => AVPixelFormat_AV_PIX_FMT_NV12,
        (VideoChroma::Yuv420, 10) => AVPixelFormat_AV_PIX_FMT_P010LE,
        (VideoChroma::Yuv422, 8) => AVPixelFormat_AV_PIX_FMT_NV16,
        (VideoChroma::Yuv422, 10) => AVPixelFormat_AV_PIX_FMT_P210LE,
        // Yuv444 + non-{8,10} bit depths are rejected at the top of
        // `VideoEncoder::open()` so they never reach this function.
        _ => AVPixelFormat_AV_PIX_FMT_NV12,
    }
}

/// Pick the QSV system-memory layout for the caller's chroma + bit-depth.
/// FFmpeg's `h264_qsv` / `hevc_qsv` wrappers reject `yuv420p` at
/// `avcodec_open2` (`AVERROR_EINVAL`, `Specified pixel format yuv420p is
/// not supported`); the encoders only accept the NV-style semi-planar
/// surfaces (`nv12` / `p010le` / `nv16` / `p210le` in sysmem, or `qsv`
/// hwframes). bilbycast uses the sysmem NV-style layout — the QSV
/// wrapper internally uploads the bytes onto an `mfxFrameSurface1` GPU
/// surface so we don't need to wire a `hw_frames_ctx` here. The
/// per-call packer is identical in shape to the VAAPI sysmem source
/// (Y plane direct copy + U/V byte-interleaved into the chroma plane);
/// the encoder consumes `self.frame` directly, no `av_hwframe_transfer_data`
/// step.
fn qsv_pix_fmt_for(chroma: VideoChroma, bit_depth: u8) -> AVPixelFormat {
    match (chroma, bit_depth) {
        (VideoChroma::Yuv420, 8) => AVPixelFormat_AV_PIX_FMT_NV12,
        (VideoChroma::Yuv420, 10) => AVPixelFormat_AV_PIX_FMT_P010LE,
        (VideoChroma::Yuv422, 8) => AVPixelFormat_AV_PIX_FMT_NV16,
        (VideoChroma::Yuv422, 10) => AVPixelFormat_AV_PIX_FMT_P210LE,
        // Yuv444 + non-{8,10} bit depths are rejected at the top of
        // `VideoEncoder::open()` so they never reach this function.
        _ => AVPixelFormat_AV_PIX_FMT_NV12,
    }
}

// SAFETY: AVCodecContext is per-instance with no shared global state.
unsafe impl Send for VideoEncoder {}

impl VideoEncoder {
    /// Open a video encoder for the specified backend.
    ///
    /// Returns `EncoderDisabled` if the build was compiled without the
    /// matching feature flag. Returns `EncoderNotFound` if the feature
    /// is present but the vendored FFmpeg fails to locate the encoder
    /// at runtime (unusual — usually indicates a broken build).
    pub fn open(config: &VideoEncoderConfig) -> Result<Self, VideoEncoderError> {
        // Field coding: refuse a backend that cannot do it before anything
        // else — it is a property of the backend, not of this build or host —
        // with a dedicated error, so a resolver chain falls through to one
        // that can instead of silently coding progressive (VAAPI and RKMPP
        // ignore AV_CODEC_FLAG_INTERLACED_DCT; no HEVC wrapper codes fields).
        if config.field_order.is_some() && !config.codec.supports_field_coding() {
            return Err(VideoEncoderError::FieldCodingUnsupported(config.codec));
        }
        let sample_aspect_ratio = match config.sample_aspect_ratio {
            Some((n, d)) => Some(reduce_sar(n, d)?),
            None => None,
        };

        // Compile-time gate: refuse to even try opening a backend the
        // build was configured to omit.
        match config.codec {
            VideoEncoderCodec::X264 => {
                if !cfg!(feature = "video-encoder-x264") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
            }
            VideoEncoderCodec::X265 => {
                if !cfg!(feature = "video-encoder-x265") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
            }
            VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc => {
                if !cfg!(feature = "video-encoder-nvenc") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
            }
            VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv => {
                if !cfg!(feature = "video-encoder-qsv") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
            }
            VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi => {
                if !cfg!(feature = "video-encoder-vaapi") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
                // VAAPI encoder supports the broadcast contribution
                // matrix: 4:2:0 + 4:2:2, 8-bit + 10-bit. Mapping to
                // VAAPI surface formats:
                //
                //   chroma × depth  → sw_format    HEVC profile
                //   ──────────────────────────────────────────────
                //   Yuv420 × 8      → NV12         Main
                //   Yuv420 × 10     → P010LE       Main 10
                //   Yuv422 × 8      → NV16         Main 4:2:2 (rare)
                //   Yuv422 × 10     → P210LE       Main 4:2:2 10
                //
                // 4:4:4 (NV24) is staged for follow-up. Driver support
                // varies — Intel iHD on Tiger Lake (11th gen) and newer
                // covers HEVC 4:2:2 8/10-bit; AMD VCN HEVC encoder
                // generally rejects 4:2:2 at `avcodec_open2` (broadcast
                // contribution shops on AMD typically pick libx265 for
                // 4:2:2). The host probe surfaces this per-(codec,
                // chroma, bit-depth) so the manager UI can gate the
                // dropdown accordingly.
                if config.chroma == VideoChroma::Yuv444 {
                    return Err(VideoEncoderError::InvalidInput(
                        "VAAPI encode does not support chroma=yuv444p (NV24 packer staged for follow-up)".into(),
                    ));
                }
                if config.bit_depth != 8 && config.bit_depth != 10 {
                    return Err(VideoEncoderError::InvalidInput(format!(
                        "VAAPI encode supports bit_depth=8 or 10 (got {}-bit)",
                        config.bit_depth,
                    )));
                }
                // H.264 has no Main10 / Main 4:2:2 profile in any
                // VAAPI implementation. Reject early; otherwise
                // `avcodec_open2` surfaces an opaque EINVAL.
                if config.codec == VideoEncoderCodec::H264Vaapi
                    && (config.bit_depth != 8 || config.chroma != VideoChroma::Yuv420)
                {
                    return Err(VideoEncoderError::InvalidInput(
                        "h264_vaapi supports 4:2:0 8-bit only — use hevc_vaapi for 4:2:2 / 10-bit broadcast contribution".into(),
                    ));
                }
            }
            VideoEncoderCodec::H264Rkmpp | VideoEncoderCodec::HevcRkmpp => {
                if !cfg!(feature = "video-encoder-rkmpp") {
                    return Err(VideoEncoderError::EncoderDisabled(config.codec));
                }
                // Rockchip MPP H.264/HEVC encoders are 8-bit 4:2:0 ONLY.
                // The RK3568 / RK3588 VEPU has no 4:2:2, no 4:4:4, and no
                // 10-bit encode path (10-bit on RK3588 is a *decode*-only
                // capability). Reject anything else up front so the operator
                // gets a clear error instead of an opaque avcodec_open2
                // EINVAL — this is also what keeps a 10-bit / 4:2:2 request
                // from ever resolving to RKMPP on the edge auto-resolver.
                if config.chroma != VideoChroma::Yuv420 {
                    return Err(VideoEncoderError::InvalidInput(
                        "RKMPP encode supports chroma=yuv420p only (the Rockchip VEPU is 4:2:0; use libx264/libx265 for 4:2:2 / 4:4:4)".into(),
                    ));
                }
                if config.bit_depth != 8 {
                    return Err(VideoEncoderError::InvalidInput(format!(
                        "RKMPP encode supports bit_depth=8 only (the Rockchip VEPU has no 10-bit encode path; got {}-bit — use libx265 for 10-bit HEVC)",
                        config.bit_depth,
                    )));
                }
            }
        }

        if config.width == 0 || config.height == 0 {
            return Err(VideoEncoderError::InvalidInput(
                "width and height must be non-zero".into(),
            ));
        }
        // Each field of a 4:2:0 frame needs an even number of luma rows (so
        // a whole number of chroma rows), i.e. a frame height divisible by 4;
        // 4:2:2 / 4:4:4 fields only need the frame height to be even.
        // libx264 refuses otherwise with an opaque AVERROR_EXTERNAL.
        if config.field_order.is_some() {
            let multiple = if config.chroma == VideoChroma::Yuv420 { 4 } else { 2 };
            if !config.height.is_multiple_of(multiple) {
                return Err(VideoEncoderError::InvalidInput(format!(
                    "interlaced encode needs a frame height divisible by {multiple} for {}, got {}",
                    config.chroma.as_str(),
                    config.height
                )));
            }
        }
        if config.fps_num == 0 || config.fps_den == 0 {
            return Err(VideoEncoderError::InvalidInput(
                "fps_num and fps_den must be non-zero".into(),
            ));
        }
        if config.bit_depth != 8 && config.bit_depth != 10 {
            return Err(VideoEncoderError::InvalidInput(format!(
                "bit_depth must be 8 or 10, got {}",
                config.bit_depth
            )));
        }
        // NVENC's pixel-format matrix is narrower than libx264/x265. Reject
        // 10-bit 4:2:2 / 4:4:4 here rather than letting avcodec_open2
        // return an opaque error.
        if matches!(
            config.codec,
            VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc
        ) {
            if config.codec == VideoEncoderCodec::H264Nvenc && config.bit_depth != 8 {
                return Err(VideoEncoderError::InvalidInput(
                    "h264_nvenc requires bit_depth=8".into(),
                ));
            }
            if config.chroma == VideoChroma::Yuv444 {
                return Err(VideoEncoderError::InvalidInput(
                    "NVENC backends do not support chroma=yuv444p".into(),
                ));
            }
            if config.chroma == VideoChroma::Yuv422 {
                // NVENC has no 4:2:2 input path on any GPU generation
                // (Pascal through Ada Lovelace) — both H.264 and HEVC
                // are 4:2:0 + 4:4:4 only. Reject up front so the
                // operator gets a clear error instead of an opaque
                // avcodec_open2 EINVAL at first frame.
                return Err(VideoEncoderError::InvalidInput(
                    "NVENC backends do not support chroma=yuv422p (NVENC is 4:2:0 / 4:4:4 only)".into(),
                ));
            }
        }
        // QSV's pixel-format matrix is similar to NVENC: h264_qsv is
        // 8-bit only (use hevc_qsv for 10-bit on supported hardware), and
        // neither QSV variant supports 4:4:4 chroma in oneVPL today.
        if matches!(
            config.codec,
            VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv
        ) {
            if config.codec == VideoEncoderCodec::H264Qsv && config.bit_depth != 8 {
                return Err(VideoEncoderError::InvalidInput(
                    "h264_qsv requires bit_depth=8 (use hevc_qsv for 10-bit)".into(),
                ));
            }
            if config.chroma == VideoChroma::Yuv444 {
                return Err(VideoEncoderError::InvalidInput(
                    "QSV backends do not support chroma=yuv444p".into(),
                ));
            }
        }

        let pix_fmt = resolve_pix_fmt(config.chroma, config.bit_depth)?;

        unsafe {
            // FFmpeg encoder name → *const c_char (NUL-terminated).
            let name_cstr = std::ffi::CString::new(config.codec.ffmpeg_name())
                .map_err(|_| VideoEncoderError::InvalidInput("null byte in codec name".into()))?;
            let codec_ptr = avcodec_find_encoder_by_name(name_cstr.as_ptr());
            if codec_ptr.is_null() {
                return Err(VideoEncoderError::EncoderNotFound(config.codec));
            }

            let ctx = avcodec_alloc_context3(codec_ptr);
            if ctx.is_null() {
                return Err(VideoEncoderError::AllocContext);
            }

            (*ctx).width = config.width as i32;
            (*ctx).height = config.height as i32;
            (*ctx).pix_fmt = pix_fmt;
            // The declared time_base MUST match the units of the pts values
            // the caller feeds `encode_frame` — libx264's VBV rate control
            // does real arithmetic on pts deltas and segfaults when they are
            // wildly larger than a frame duration (90 kHz ticks read against
            // a 1/fps timebase = "frames minutes apart"). Default (0/0) is
            // the historical 1/fps frame-counter contract; 90 kHz ingest
            // paths declare 1/90000. See `VideoEncoderConfig::time_base_num`.
            if config.time_base_num != 0 && config.time_base_den != 0 {
                (*ctx).time_base.num = config.time_base_num as i32;
                (*ctx).time_base.den = config.time_base_den as i32;
            } else {
                // time_base = 1 / fps (single tick per frame)
                (*ctx).time_base.num = config.fps_den as i32;
                (*ctx).time_base.den = config.fps_num as i32;
            }
            // `framerate` carries the true frame cadence independently of the
            // pts timebase, so rate control is correct in both modes.
            (*ctx).framerate.num = config.fps_num as i32;
            (*ctx).framerate.den = config.fps_den as i32;
            (*ctx).gop_size = config.gop_size as i32;
            (*ctx).max_b_frames = config.max_b_frames as i32;

            // Field coding (see `VideoEncoderConfig::field_order`). The
            // flags are what the wrappers read — libx264 `b_interlaced`
            // (MBAFF; x264 then turns on `pic_struct` in the picture-timing
            // SEI by itself, and follows the per-frame TOP_FIELD_FIRST flag
            // for `b_tff` by reconfiguring, so no `x264-params` are needed),
            // nvenc `frameFieldMode`, qsvenc `PicStruct` + 32-line height
            // alignment. `field_order` is the container-level statement of
            // the same thing. Progressive leaves both at libavcodec's
            // defaults, as before.
            if let Some(order) = config.field_order {
                (*ctx).flags |=
                    (AV_CODEC_FLAG_INTERLACED_DCT | AV_CODEC_FLAG_INTERLACED_ME) as i32;
                (*ctx).field_order = if order.is_top_field_first() {
                    AVFieldOrder_AV_FIELD_TT
                } else {
                    AVFieldOrder_AV_FIELD_BB
                };
            }
            // Sample aspect ratio → VUI `aspect_ratio_idc` / `sar_*`. Read at
            // open by libx264 (and re-read per frame), libx265, nvenc, qsvenc
            // and the VAAPI H.264 / HEVC header writers. Unset keeps
            // libavcodec's 0/1 ("unspecified"), as before.
            if let Some((num, den)) = sample_aspect_ratio {
                (*ctx).sample_aspect_ratio = AVRational {
                    num: num as i32,
                    den: den as i32,
                };
            }

            // VAAPI: open the hwdevice + allocate encoder-side
            // `hw_frames_ctx` BEFORE `avcodec_open2`. The decoder lazy-
            // allocates its frames context inside `vaapi_get_format_callback`
            // once it has parsed the first SPS; encoders have no equivalent
            // negotiation hook, so the pool has to be ready before open.
            //
            // Override `pix_fmt` to the HW surface format — the underlying
            // surface layout is carried by `hw_frames_ctx.sw_format` and
            // chosen by `vaapi_sw_format_for(chroma)`:
            //   • Yuv420 8-bit → NV12  (4:2:0 contribution baseline)
            //   • Yuv422 8-bit → NV16  (4:2:2 broadcast contribution)
            // The same NV-style upload packer (Y plane direct copy +
            // U/V byte-interleaved into the chroma plane) handles both
            // — the only thing that differs is the chroma plane row
            // count, which `chroma_height()` already encodes.
            // QSV: override `pix_fmt` to the NV-style sysmem layout
            // FFmpeg's `h264_qsv` / `hevc_qsv` wrappers actually accept
            // (NV12 / P010LE / NV16 / P210LE). The previous code passed
            // through `yuv420p` from `resolve_pix_fmt`, which trips
            // `avcodec_open2` with `AVERROR_EINVAL` and the operator-
            // visible "Specified pixel format yuv420p is not supported
            // by the h264_qsv encoder" log line. The probe at
            // `probe.rs::probe_pix_fmt_for_chroma` already uses NV12 for
            // QSV; the runtime encoder open just needed to match.
            // FFmpeg's QSV wrapper internally copies the sysmem bytes
            // onto an `mfxFrameSurface1` GPU surface — we don't need to
            // wire `hw_frames_ctx` here. The per-frame packer is the
            // same shape as the VAAPI sysmem source (Y plane direct
            // copy + U/V byte-interleaved into the chroma plane), but
            // writes straight into `self.frame`.
            let is_qsv = matches!(
                config.codec,
                VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv
            );
            if is_qsv {
                (*ctx).pix_fmt = qsv_pix_fmt_for(config.chroma, config.bit_depth);
            }
            // RKMPP feeds the same NV12 sysmem layout as QSV. FFmpeg's
            // `h264_rkmpp` / `hevc_rkmpp` encoders advertise NV12 (and
            // YUV420P) in their `pix_fmts`; when handed a plain sysmem NV12
            // frame with no caller-supplied `hw_device_ctx`, the encoder
            // auto-creates its own `AV_HWDEVICE_TYPE_RKMPP` device and copies
            // the frame into an MPP/DRM buffer internally — so, exactly like
            // QSV, we do NOT wire a `hw_frames_ctx` here. RKMPP is 8-bit
            // 4:2:0 only (enforced at the top of `open()`), so NV12 is the
            // only surface it ever needs.
            let is_rkmpp = matches!(
                config.codec,
                VideoEncoderCodec::H264Rkmpp | VideoEncoderCodec::HevcRkmpp
            );
            if is_rkmpp {
                (*ctx).pix_fmt = AVPixelFormat_AV_PIX_FMT_NV12;
            }
            // Effective QSV pipeline depth: 0 means "unset" and behaves
            // like 1 (synchronous). Clamp the top so a wild config value
            // can't make libmfx allocate an absurd surface pool.
            let qsv_async_depth: u32 = if is_qsv {
                config.async_depth.clamp(1, 16)
            } else {
                1
            };

            let mut vaapi_device: Option<VaapiDevice> = None;
            let mut hw_frames_ref: *mut AVBufferRef = std::ptr::null_mut();
            let is_vaapi = matches!(
                config.codec,
                VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi
            );
            if is_vaapi {
                (*ctx).pix_fmt = AVPixelFormat_AV_PIX_FMT_VAAPI;

                let device = match VaapiDevice::open(None) {
                    Ok(d) => d,
                    Err(video_codec::VideoError::HwDeviceCreate(code)) => {
                        let mut c = ctx;
                        avcodec_free_context(&mut c);
                        return Err(VideoEncoderError::OpenCodec(code));
                    }
                    Err(_) => {
                        let mut c = ctx;
                        avcodec_free_context(&mut c);
                        return Err(VideoEncoderError::OpenCodec(-22)); // EINVAL
                    }
                };
                (*ctx).hw_device_ctx = device.new_buffer_ref();

                let sw_format = vaapi_sw_format_for(config.chroma, config.bit_depth);

                // Pool size: encoder reorder window (`max_b_frames + 1`)
                // + in-flight upload surface + a small headroom. VAAPI's
                // surface pool is fixed-size; `av_hwframe_get_buffer`
                // returns ENOMEM once the pool is exhausted.
                let pool_size = (config.max_b_frames as i32 + 1).max(2) + 4;
                let frames_ref = match crate::vaapi::allocate_hw_frames_ctx(
                    &device,
                    config.width as i32,
                    config.height as i32,
                    sw_format,
                    pool_size,
                ) {
                    Ok(r) => r,
                    Err(video_codec::VideoError::HwFramesInit(code)) => {
                        let mut c = ctx;
                        avcodec_free_context(&mut c);
                        drop(device);
                        return Err(VideoEncoderError::OpenCodec(code));
                    }
                    Err(_) => {
                        let mut c = ctx;
                        avcodec_free_context(&mut c);
                        drop(device);
                        return Err(VideoEncoderError::OpenCodec(-22)); // EINVAL
                    }
                };
                (*ctx).hw_frames_ctx = av_buffer_ref(frames_ref);
                hw_frames_ref = frames_ref;
                vaapi_device = Some(device);
            }

            // Rate control. `Crf` leaves bit_rate unset (the encoder uses
            // the CRF value instead). CBR clamps min=max=target. VBR/ABR
            // set bit_rate and optionally rc_max_rate for a cap.
            match config.rate_control {
                VideoRateControl::Crf => {}
                VideoRateControl::Cbr => {
                    let br = (config.bitrate_kbps as i64) * 1000;
                    (*ctx).bit_rate = br;
                    (*ctx).rc_min_rate = br;
                    (*ctx).rc_max_rate = br;
                    (*ctx).rc_buffer_size = (br * 2) as i32; // 2 s VBV
                }
                VideoRateControl::Vbr | VideoRateControl::Abr => {
                    (*ctx).bit_rate = (config.bitrate_kbps as i64) * 1000;
                    if config.max_bitrate_kbps > 0 {
                        (*ctx).rc_max_rate = (config.max_bitrate_kbps as i64) * 1000;
                        (*ctx).rc_buffer_size = ((config.max_bitrate_kbps as i64) * 2000) as i32;
                    }
                }
            }

            // Colour metadata — only set when operator provided a value so
            // we don't override the encoder's reasonable defaults.
            if let Some(v) = parse_color_primaries(&config.color_primaries) {
                (*ctx).color_primaries = v;
            }
            if let Some(v) = parse_color_transfer(&config.color_transfer) {
                (*ctx).color_trc = v;
            }
            if let Some(v) = parse_color_matrix(&config.color_matrix) {
                (*ctx).colorspace = v;
            }
            if let Some(v) = parse_color_range(&config.color_range) {
                (*ctx).color_range = v;
            }

            if config.global_header {
                (*ctx).flags |= AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }
            // Closed GOP on libx265, whose FFmpeg wrapper (unlike libx264's
            // and h264_qsv's, which default to `+cgop`) leaves x265's open
            // GOP on: there every keyframe after the first, a forced IDR
            // included, is written as a CRA. Closed, a forced keyframe is an
            // IDR (`forced_idr_option`), and so is every natural one.
            if config.codec == VideoEncoderCodec::X265 {
                (*ctx).flags |= AV_CODEC_FLAG_CLOSED_GOP as i32;
            }

            // Codec-private options (preset / profile / tune / level / refs /
            // crf). All four supported backends accept `preset` as a named
            // string option; libx264 and libx265 additionally understand
            // `profile`, `level`, `refs`, and `crf`. NVENC consumes `preset`
            // and `cq` (for constant-quality).
            let mut opts: *mut AVDictionary = std::ptr::null_mut();
            let preset_key = std::ffi::CString::new("preset").unwrap();
            let preset_val = std::ffi::CString::new(config.preset.as_str()).unwrap();
            av_dict_set(&mut opts, preset_key.as_ptr(), preset_val.as_ptr(), 0);

            if let Some(profile) = config.profile.as_str() {
                // x264 / x265 carry their own profile tables (e.g. x265
                // understands "main422-10", "main422-10-intra"); pass through
                // verbatim there. The HW backends (hevc_vaapi, hevc_qsv,
                // hevc_nvenc) parse `profile` against libavcodec's generic
                // `ff_hevc_profiles` / `ff_h264_profiles` tables which use
                // *FFmpeg's* canonical names — "Main", "Main 10", "Rext",
                // "High 4:2:2", etc. Operator-facing config (and the doc
                // matrix) uses the x264 / x265 spellings everywhere, so
                // remap before handing them to a HW backend or
                // `avcodec_open2` returns an opaque EINVAL (the symptom
                // that surfaced as F1's sibling regression in cellPTP7b).
                // `None` = this backend must not be sent a `profile` at all
                // (RKMPP, for a spelling its integer option would reject).
                if let Some(remapped) = translate_profile_for_backend(config.codec, profile) {
                    let profile_key = std::ffi::CString::new("profile").unwrap();
                    let profile_val = std::ffi::CString::new(remapped).unwrap();
                    av_dict_set(&mut opts, profile_key.as_ptr(), profile_val.as_ptr(), 0);
                }
            }

            // Tuning: configurable. Empty string = don't pass to encoder
            // (let it choose). Default remains "zerolatency" via the
            // VideoEncoderConfig default.
            if !config.tune.is_empty() {
                let tune_key = std::ffi::CString::new("tune").unwrap();
                let tune_val = std::ffi::CString::new(config.tune.as_str())
                    .map_err(|_| VideoEncoderError::InvalidInput("tune contains NUL".into()))?;
                av_dict_set(&mut opts, tune_key.as_ptr(), tune_val.as_ptr(), 0);
            }

            if !config.level.is_empty() {
                let level_key = std::ffi::CString::new("level").unwrap();
                let level_val = std::ffi::CString::new(config.level.as_str())
                    .map_err(|_| VideoEncoderError::InvalidInput("level contains NUL".into()))?;
                av_dict_set(&mut opts, level_key.as_ptr(), level_val.as_ptr(), 0);
            }

            if config.refs > 0 {
                let refs_key = std::ffi::CString::new("refs").unwrap();
                let refs_val = std::ffi::CString::new(config.refs.to_string()).unwrap();
                av_dict_set(&mut opts, refs_key.as_ptr(), refs_val.as_ptr(), 0);
            }

            if matches!(config.rate_control, VideoRateControl::Crf) {
                // libx264/x265 use `crf`; NVENC uses `cq`. Setting both is
                // harmless on the encoder that doesn't understand the other.
                let crf_val_str = std::ffi::CString::new(config.crf.to_string()).unwrap();
                let crf_key = std::ffi::CString::new("crf").unwrap();
                av_dict_set(&mut opts, crf_key.as_ptr(), crf_val_str.as_ptr(), 0);
                let cq_key = std::ffi::CString::new("cq").unwrap();
                av_dict_set(&mut opts, cq_key.as_ptr(), crf_val_str.as_ptr(), 0);
                // NVENC needs the rc mode flipped explicitly.
                if matches!(
                    config.codec,
                    VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc
                ) {
                    let rc_key = std::ffi::CString::new("rc").unwrap();
                    let rc_val = std::ffi::CString::new("vbr").unwrap();
                    av_dict_set(&mut opts, rc_key.as_ptr(), rc_val.as_ptr(), 0);
                }
            } else if matches!(config.rate_control, VideoRateControl::Cbr) {
                // Surface CBR explicitly per backend:
                //   x264 / x265 — bitstream HRD signalling (`nal-hrd=cbr`).
                //   NVENC      — native `rc=cbr` private option.
                //   VAAPI      — native `rc_mode=CBR` private option.
                //   QSV        — auto-selects MFX_RATECONTROL_CBR from
                //                bit_rate == rc_min_rate == rc_max_rate
                //                (set above); no private option exists.
                if matches!(config.codec, VideoEncoderCodec::X264) {
                    let xkey = std::ffi::CString::new("x264-params").unwrap();
                    let xval = std::ffi::CString::new("nal-hrd=cbr").unwrap();
                    av_dict_set(&mut opts, xkey.as_ptr(), xval.as_ptr(), 0);
                } else if matches!(config.codec, VideoEncoderCodec::X265) {
                    let xkey = std::ffi::CString::new("x265-params").unwrap();
                    let xval = std::ffi::CString::new("nal-hrd=cbr").unwrap();
                    av_dict_set(&mut opts, xkey.as_ptr(), xval.as_ptr(), 0);
                } else if matches!(
                    config.codec,
                    VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc
                ) {
                    let rc_key = std::ffi::CString::new("rc").unwrap();
                    let rc_val = std::ffi::CString::new("cbr").unwrap();
                    av_dict_set(&mut opts, rc_key.as_ptr(), rc_val.as_ptr(), 0);
                } else if matches!(
                    config.codec,
                    VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi
                ) {
                    let rc_key = std::ffi::CString::new("rc_mode").unwrap();
                    let rc_val = std::ffi::CString::new("CBR").unwrap();
                    av_dict_set(&mut opts, rc_key.as_ptr(), rc_val.as_ptr(), 0);
                }
            }

            // ── Low-latency settings for QSV / NVENC / VAAPI ─────────────
            //
            // Each HW encoder has its own internal pipeline depth that, by
            // default, prioritises throughput over latency. Left alone, the
            // pipeline buffers ~1 second of frames between input and output
            // — small for VOD, fatal for live transcode because audio (which
            // has ~zero pipeline depth) emits at source rate while video
            // lags by the encoder's buffer. The receiver sees audio's PTS
            // racing ahead of video's PTS and shows lip-sync drift on the
            // order of the encoder buffer.
            //
            // The default `async_depth = 1` on QSV (config.async_depth
            // unset) and the equivalent settings on the other HW backends
            // collapse the pipeline to one-frame-in / one-frame-out,
            // matching the audio encoder's real-time behaviour and keeping
            // A/V locked together end-to-end.
            //
            // Throughput-critical callers (ST 2110 uncompressed-video
            // ingest, where the source raster outruns a per-frame
            // submit-then-sync round trip — hevc_qsv caps at ~30 fps on
            // 2160p50 synchronously vs 85 fps pipelined on the same iGPU)
            // opt IN to pipelining via `config.async_depth > 1`. That
            // keeps `async_depth` frames in flight: latency grows by the
            // depth, PTS pass through unchanged, and the rate-control
            // look-ahead window stays disabled either way so the ~1 s
            // buffering failure mode can't return.
            if matches!(
                config.codec,
                VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv
            ) {
                let async_depth_key = std::ffi::CString::new("async_depth").unwrap();
                let async_depth_val =
                    std::ffi::CString::new(qsv_async_depth.to_string()).unwrap();
                av_dict_set(
                    &mut opts,
                    async_depth_key.as_ptr(),
                    async_depth_val.as_ptr(),
                    0,
                );
                // Disable the rate-control look-ahead window (FFmpeg's QSV
                // wrapper exposes this as `look_ahead`). HEVC QSV defaults
                // to off; H.264 QSV defaults to on. Forcing it off for
                // both keeps live latency predictable.
                let lookahead_key = std::ffi::CString::new("look_ahead").unwrap();
                let lookahead_val = std::ffi::CString::new("0").unwrap();
                av_dict_set(
                    &mut opts,
                    lookahead_key.as_ptr(),
                    lookahead_val.as_ptr(),
                    0,
                );
            } else if matches!(
                config.codec,
                VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc
            ) {
                // NVENC's lookahead defaults to 0; explicitly pin it for
                // safety and force `delay = 0` so the encoder emits frame
                // N immediately after frame N is sent (no async pipeline).
                let delay_key = std::ffi::CString::new("delay").unwrap();
                let delay_val = std::ffi::CString::new("0").unwrap();
                av_dict_set(&mut opts, delay_key.as_ptr(), delay_val.as_ptr(), 0);
                let zerolat_key = std::ffi::CString::new("zerolatency").unwrap();
                let zerolat_val = std::ffi::CString::new("1").unwrap();
                av_dict_set(
                    &mut opts,
                    zerolat_key.as_ptr(),
                    zerolat_val.as_ptr(),
                    0,
                );
            } else if matches!(
                config.codec,
                VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi
            ) {
                // VAAPI's `async_depth` plays the same role as QSV's; pin
                // to 1 for live transcoding.
                let async_depth_key = std::ffi::CString::new("async_depth").unwrap();
                let async_depth_val = std::ffi::CString::new("1").unwrap();
                av_dict_set(
                    &mut opts,
                    async_depth_key.as_ptr(),
                    async_depth_val.as_ptr(),
                    0,
                );
            }

            // A forced keyframe (`force_next_keyframe`) must be an IDR:
            // see `forced_idr_option` for what each wrapper codes otherwise.
            if let Some(name) = forced_idr_option(config.codec) {
                let key = std::ffi::CString::new(name).unwrap();
                let val = std::ffi::CString::new("1").unwrap();
                av_dict_set(&mut opts, key.as_ptr(), val.as_ptr(), 0);
            }

            let ret = avcodec_open2(ctx, codec_ptr, &mut opts);
            av_dict_free(&mut opts);
            if ret < 0 {
                let mut c = ctx;
                avcodec_free_context(&mut c);
                if !hw_frames_ref.is_null() {
                    av_buffer_unref(&mut hw_frames_ref);
                }
                drop(vaapi_device);
                return Err(VideoEncoderError::OpenCodec(ret));
            }

            let frame = av_frame_alloc();
            if frame.is_null() {
                let mut c = ctx;
                avcodec_free_context(&mut c);
                if !hw_frames_ref.is_null() {
                    av_buffer_unref(&mut hw_frames_ref);
                }
                drop(vaapi_device);
                return Err(VideoEncoderError::AllocFrame);
            }
            // Sysmem source frame for the VAAPI upload path; null for SW.
            let mut sw_frame: *mut AVFrame = std::ptr::null_mut();
            if is_vaapi {
                // Don't pre-allocate the encoder-input frame's buffer.
                // Per `encode_frame` call we `av_frame_unref` to release
                // the prior surface and `av_hwframe_get_buffer` to pull
                // a fresh one from the pool.
                (*frame).width = (*ctx).width;
                (*frame).height = (*ctx).height;
                (*frame).format = AVPixelFormat_AV_PIX_FMT_VAAPI;

                // Sysmem source frame in NV12 layout — populated per
                // call from the caller's planar Y/U/V then handed to
                // `av_hwframe_transfer_data`.
                let s = av_frame_alloc();
                if s.is_null() {
                    let mut f = frame;
                    let mut c = ctx;
                    av_frame_free(&mut f);
                    avcodec_free_context(&mut c);
                    if !hw_frames_ref.is_null() {
                        av_buffer_unref(&mut hw_frames_ref);
                    }
                    drop(vaapi_device);
                    return Err(VideoEncoderError::AllocFrame);
                }
                (*s).width = config.width as i32;
                (*s).height = config.height as i32;
                // Match the surface layout: NV12 / P010LE for 4:2:0,
                // NV16 / P210LE for 4:2:2. `av_hwframe_transfer_data`
                // requires the sysmem source's `format` to equal the
                // VAAPI hw_frames_ctx `sw_format`.
                (*s).format = vaapi_sw_format_for(config.chroma, config.bit_depth);
                let ret = av_frame_get_buffer(s, 32);
                if ret < 0 {
                    let mut sf = s;
                    let mut f = frame;
                    let mut c = ctx;
                    av_frame_free(&mut sf);
                    av_frame_free(&mut f);
                    avcodec_free_context(&mut c);
                    if !hw_frames_ref.is_null() {
                        av_buffer_unref(&mut hw_frames_ref);
                    }
                    drop(vaapi_device);
                    return Err(VideoEncoderError::AllocFrameBuffer(ret));
                }
                sw_frame = s;
            } else {
                (*frame).width = (*ctx).width;
                (*frame).height = (*ctx).height;
                (*frame).format = (*ctx).pix_fmt;
                // QSV pipelined mode packs into the ring below instead of
                // `self.frame` — skip the (large, never-used) buffer.
                if !(is_qsv && qsv_async_depth > 1) {
                    let ret = av_frame_get_buffer(frame, 32);
                    if ret < 0 {
                        let mut f = frame;
                        let mut c = ctx;
                        av_frame_free(&mut f);
                        avcodec_free_context(&mut c);
                        return Err(VideoEncoderError::AllocFrameBuffer(ret));
                    }
                }
            }

            // QSV pipelined mode: pre-allocate the input-frame ring (see
            // the `qsv_ring` field doc — forward-proofing against a
            // future zero-copy qsvenc; n9.0.3 copies every submission).
            // `async_depth + 2` slots — the encoder can hold at most
            // `async_depth` submissions in flight, plus slack for the
            // one being packed.
            let mut qsv_ring: Vec<*mut AVFrame> = Vec::new();
            if is_qsv && qsv_async_depth > 1 {
                for _ in 0..(qsv_async_depth as usize + 2) {
                    let rf = av_frame_alloc();
                    let ret = if rf.is_null() {
                        0
                    } else {
                        (*rf).width = (*ctx).width;
                        (*rf).height = (*ctx).height;
                        (*rf).format = (*ctx).pix_fmt;
                        av_frame_get_buffer(rf, 32)
                    };
                    if rf.is_null() || ret < 0 {
                        if !rf.is_null() {
                            let mut rf2 = rf;
                            av_frame_free(&mut rf2);
                        }
                        for slot in qsv_ring.iter_mut() {
                            av_frame_free(slot);
                        }
                        let mut f = frame;
                        let mut c = ctx;
                        av_frame_free(&mut f);
                        avcodec_free_context(&mut c);
                        return Err(if rf.is_null() {
                            VideoEncoderError::AllocFrame
                        } else {
                            VideoEncoderError::AllocFrameBuffer(ret)
                        });
                    }
                    qsv_ring.push(rf);
                }
            }

            let packet = av_packet_alloc();
            if packet.is_null() {
                let mut f = frame;
                let mut c = ctx;
                av_frame_free(&mut f);
                if !sw_frame.is_null() {
                    let mut sf = sw_frame;
                    av_frame_free(&mut sf);
                }
                for slot in qsv_ring.iter_mut() {
                    av_frame_free(slot);
                }
                avcodec_free_context(&mut c);
                if !hw_frames_ref.is_null() {
                    av_buffer_unref(&mut hw_frames_ref);
                }
                drop(vaapi_device);
                return Err(VideoEncoderError::AllocPacket);
            }

            // Snapshot extradata (SPS/PPS) if the encoder produced it
            // during `open` — it's the bitstream out-of-band parameters
            // required by callers that negotiate via SDP / FLV metadata.
            let extradata = if !(*ctx).extradata.is_null() && (*ctx).extradata_size > 0 {
                let bytes = std::slice::from_raw_parts(
                    (*ctx).extradata,
                    (*ctx).extradata_size as usize,
                );
                Some(bytes.to_vec())
            } else {
                None
            };

            Ok(Self {
                ctx,
                frame,
                packet,
                codec: config.codec,
                width: config.width,
                height: config.height,
                fps_num: config.fps_num,
                fps_den: config.fps_den,
                chroma: config.chroma,
                bit_depth: config.bit_depth,
                frame_count: 0,
                extradata,
                force_idr_next: false,
                vaapi_device,
                hw_frames_ref,
                sw_frame,
                qsv_ring,
                qsv_ring_idx: 0,
                field_order: config.field_order,
                sample_aspect_ratio,
            })
        }
    }

    /// Field order the encoder codes, or `None` for progressive — what it
    /// was opened with, as updated by [`Self::set_frame_field_order`].
    pub fn field_order(&self) -> Option<VideoFieldOrder> {
        self.field_order
    }

    /// Change the field order stamped on subsequent frames — for a source
    /// switch from a TFF to a BFF feed (or back) without reopening. Only an
    /// encoder opened for field coding can change it: progressive vs.
    /// interlaced is fixed at open (`AV_CODEC_FLAG_INTERLACED_DCT`), so a
    /// progressive encoder returns `InvalidInput`.
    pub fn set_frame_field_order(
        &mut self,
        order: VideoFieldOrder,
    ) -> Result<(), VideoEncoderError> {
        if self.field_order.is_none() {
            return Err(VideoEncoderError::InvalidInput(
                "encoder was opened progressive; field coding is fixed at open".into(),
            ));
        }
        self.field_order = Some(order);
        Ok(())
    }

    /// Sample aspect ratio the encoder signals, reduced, or `None` when
    /// unspecified.
    pub fn sample_aspect_ratio(&self) -> Option<(u32, u32)> {
        self.sample_aspect_ratio
    }

    /// Change the sample aspect ratio signalled from the next frame on — for
    /// a source whose aspect changes mid-stream (an SD service switching
    /// between 16:9 and 4:3 programmes) or a switch to a source of another
    /// shape, without reopening.
    ///
    /// Only libx264 follows it: its wrapper compares
    /// `AVCodecContext.sample_aspect_ratio` with the VUI on every frame and
    /// reconfigures x264 (`reconfig_encoder` in `libx264.c`), whose next SPS
    /// carries the new ratio. An IDR is forced here so that SPS goes out at
    /// once, when the encoder repeats its headers in-band (`global_header =
    /// false`; with out-of-band headers the receiver never sees it). Every
    /// other backend reads the ratio only at open — libx265, qsvenc, the
    /// VAAPI and RKMPP header writers — and returns `Ok(false)` with nothing
    /// changed; so does NVENC, whose wrapper does reconfigure its display
    /// aspect per frame but has not been verified to re-signal it — and so
    /// does libx264 for `None` once it signals a ratio, which it cannot
    /// withdraw (ask for 1:1, which a receiver reads the same way). With a
    /// `tune` other than `zerolatency`, a keyframe still in x264's lookahead
    /// when the ratio changes is written with the new one. `Ok(true)` when
    /// the encoder now signals `sar` (including when it already did).
    pub fn set_sample_aspect_ratio(
        &mut self,
        sar: Option<(u32, u32)>,
    ) -> Result<bool, VideoEncoderError> {
        let sar = sar.map(|(n, d)| reduce_sar(n, d)).transpose()?;
        if sar == self.sample_aspect_ratio {
            return Ok(true);
        }
        // libx264 cannot withdraw a ratio once it has signalled one: the
        // unspecified 0/1 never reaches its SPS again.
        if !follows_sample_aspect_ratio(self.codec)
            || (sar.is_none() && self.sample_aspect_ratio.is_some())
        {
            return Ok(false);
        }
        let (num, den) = sar.unwrap_or((0, 1));
        // SAFETY: `ctx` is the open codec context this encoder owns; the
        // wrapper reads the field on the next `avcodec_send_frame`.
        unsafe {
            (*self.ctx).sample_aspect_ratio = AVRational {
                num: num as i32,
                den: den as i32,
            };
        }
        self.sample_aspect_ratio = sar;
        self.force_idr_next = true;
        Ok(true)
    }

    /// Chroma subsampling the encoder was opened with.
    pub fn chroma(&self) -> VideoChroma {
        self.chroma
    }

    /// Sample bit depth the encoder was opened with (8 or 10).
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// The backend this encoder was opened for.
    pub fn codec(&self) -> VideoEncoderCodec {
        self.codec
    }

    /// Output resolution.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Configured frame rate (numerator / denominator).
    pub fn frame_rate(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den)
    }

    /// Out-of-band bitstream headers (SPS/PPS for H.264, VPS/SPS/PPS for
    /// HEVC). `None` if the encoder emits headers inline.
    pub fn extradata(&self) -> Option<&[u8]> {
        self.extradata.as_deref()
    }

    /// Arm a one-shot IDR request on the next encoded frame, and say whether
    /// this backend will honour it
    /// ([`VideoEncoderCodec::honours_forced_keyframe`]).
    ///
    /// The next call to [`encode_frame`](Self::encode_frame) marks its
    /// `AVFrame.pict_type = AV_PICTURE_TYPE_I` before sending to the
    /// encoder, which libx264, libx265, NVENC, QSV and VAAPI code as an IDR
    /// (with `AV_PKT_FLAG_KEY`) regardless of the configured GOP position.
    /// On all but VAAPI that holds only because [`open`](Self::open) sets the
    /// wrapper's forced-IDR option (`forced_idr_option`); up to
    /// video-engine 0.18.0 it did not, and NVENC coded the frame as a non-IDR
    /// intra picture and QSV as a non-IDR I frame, neither flagged a
    /// keyframe, while libx265 coded a non-IDR I picture, not flagged one,
    /// inside x265's `min-keyint` of the last keyframe and a CRA past it (with
    /// the option alone, under x265's open GOP, a CRA either way). The flag is
    /// consumed by the next encode call; subsequent frames revert to the
    /// encoder's normal rate-control-driven frame-type decisions.
    ///
    /// Used by the seamless input-switch path: when a flow switches to a
    /// different re-encoded input, the new input's encoder needs to emit a
    /// keyframe so downstream decoders can resync immediately instead of
    /// waiting up to a full GOP for the next natural IDR.
    ///
    /// **RKMPP: a no-op, and this returns `false`.** The Rockchip MPP
    /// encoders (`h264_rkmpp` / `hevc_rkmpp`) do **not** honour
    /// `AVFrame.pict_type = AV_PICTURE_TYPE_I` — upstream `rkmppenc.c` only
    /// *reads* `KEY_OUTPUT_INTRA` off the output packet meta to tag
    /// keyframes; it exposes no input-side forced-IDR path through avcodec
    /// (forcing an IDR needs the out-of-band MPP control call
    /// `MPP_ENC_SET_IDR_FRAME`). So on RKMPP an input switch resyncs on the
    /// encoder's next GOP IDR rather than immediately. Keep `gop_size` modest
    /// on Rockchip flows if fast switch-in is required. Tracked as a
    /// follow-up (needs a vendored rkmppenc patch, hardware-verified on an
    /// RK3568/RK3588 board).
    pub fn force_next_keyframe(&mut self) -> bool {
        self.force_idr_next = true;
        self.codec.honours_forced_keyframe()
    }

    /// Encode one decoded YUV-4:2:0 frame.
    ///
    /// The three planes `y`, `u`, `v` must already be at the encoder's
    /// output resolution (callers should run `VideoScaler` first when the
    /// source size differs). `y_stride` / `u_stride` / `v_stride` are the
    /// number of bytes between rows in the respective planes.
    ///
    /// `pts`, when `Some`, fixes the frame's presentation timestamp in
    /// the encoder time base (1 / fps_num). When `None`, the encoder
    /// counts frames monotonically from zero.
    // Public API: three planes + strides mirror AVFrame's data/linesize layout.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame(
        &mut self,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        pts: Option<i64>,
    ) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let h = self.height as usize;
        let hh = self.chroma.chroma_height(self.height) as usize;
        let w = self.width as usize;
        let ww = self.chroma.chroma_width(self.width) as usize;
        let bps = bytes_per_sample(self.bit_depth);
        // Minimum useful stride (in bytes): one sample per pixel in the
        // row, widened for 10-bit (2 bytes/sample).
        let min_y_stride = w * bps;
        let min_chroma_stride = ww * bps;

        if y.len() < y_stride * h || y_stride < min_y_stride {
            return Err(VideoEncoderError::InvalidInput(format!(
                "Y plane too small: need {}x{} (stride>={} bytes), got {} bytes at stride {}",
                w, h, min_y_stride, y.len(), y_stride
            )));
        }
        if u.len() < u_stride * hh || u_stride < min_chroma_stride {
            return Err(VideoEncoderError::InvalidInput(format!(
                "U plane too small: need {}x{} (stride>={} bytes), got {} bytes at stride {}",
                ww, hh, min_chroma_stride, u.len(), u_stride
            )));
        }
        if v.len() < v_stride * hh || v_stride < min_chroma_stride {
            return Err(VideoEncoderError::InvalidInput(format!(
                "V plane too small: need {}x{} (stride>={} bytes), got {} bytes at stride {}",
                ww, hh, min_chroma_stride, v.len(), v_stride
            )));
        }

        unsafe {
            if self.is_vaapi() {
                self.encode_frame_vaapi(y, y_stride, u, u_stride, v, v_stride, hh, ww, pts)
            } else if self.is_qsv() || self.is_rkmpp() {
                // RKMPP shares the QSV NV12 sysmem packer (Y plane copy +
                // interleaved UV into `self.frame`). Its `qsv_ring` is empty
                // (populated only for QSV pipelining), so the packer writes
                // straight into `self.frame` — safe to reuse because the
                // rkmpp encoder copies each submitted frame into its own MPP
                // buffer (av_image_copy2) and holds no reference to ours.
                self.encode_frame_qsv(y, y_stride, u, u_stride, v, v_stride, hh, ww, pts)
            } else {
                self.encode_frame_sw(y, y_stride, u, u_stride, v, v_stride, hh, pts)
            }
        }
    }

    /// True when this encoder is opened against a VAAPI backend.
    fn is_vaapi(&self) -> bool {
        matches!(
            self.codec,
            VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi
        )
    }

    /// True when this encoder is opened against a QSV backend. The
    /// encoder context's `pix_fmt` is one of the NV-style semi-planar
    /// sysmem formats (NV12 / P010LE / NV16 / P210LE) — the encoder
    /// frame's `data[0]` is the Y plane and `data[1]` is interleaved UV.
    fn is_qsv(&self) -> bool {
        matches!(
            self.codec,
            VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv
        )
    }

    /// True when this encoder is opened against an RKMPP (Rockchip MPP)
    /// backend. Like QSV, RKMPP consumes NV12 sysmem frames (`data[0]` = Y,
    /// `data[1]` = interleaved UV) and shares the `encode_frame_qsv` packer.
    /// RKMPP is 8-bit 4:2:0 only, so the surface is always NV12.
    fn is_rkmpp(&self) -> bool {
        matches!(
            self.codec,
            VideoEncoderCodec::H264Rkmpp | VideoEncoderCodec::HevcRkmpp
        )
    }

    /// SW encode path: copy three planar Y/U/V planes into the
    /// pre-allocated `self.frame` buffer and send straight to the
    /// encoder. Used by libx264 / libx265 / NVENC / QSV.
    // Takes `encode_frame`'s AVFrame-shaped plane/stride args, like its siblings.
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_frame_sw(
        &mut self,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        hh: usize,
        pts: Option<i64>,
    ) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let h = self.height as usize;
        // Copy the caller's planes into the AVFrame buffers respecting
        // the frame's internal linesize (which may differ from the
        // caller's stride due to libavutil alignment).
        copy_plane((*self.frame).data[0], (*self.frame).linesize[0], y, y_stride, h);
        copy_plane((*self.frame).data[1], (*self.frame).linesize[1], u, u_stride, hh);
        copy_plane((*self.frame).data[2], (*self.frame).linesize[2], v, v_stride, hh);

        (*self.frame).pts = pts.unwrap_or(self.frame_count);
        self.frame_count = (*self.frame).pts + 1;
        stamp_field_flags(self.frame, self.field_order);

        // One-shot IDR request: libx264, libx265 and NVENC (this path's
        // backends) code `pict_type = I` as an IDR, given the forced-IDR
        // option `open` set (`forced_idr_option`). Required
        // for seamless input switching — the downstream decoder needs
        // a keyframe on the first frame after a switch, regardless of
        // where we are in the current GOP. Always reset to NONE on
        // normal frames so the encoder's rate control stays in charge.
        if self.force_idr_next {
            (*self.frame).pict_type = AVPictureType_AV_PICTURE_TYPE_I;
            self.force_idr_next = false;
        } else {
            (*self.frame).pict_type = AVPictureType_AV_PICTURE_TYPE_NONE;
        }

        self.send_and_receive()
    }

    /// QSV encode path: pack the caller's planar YUV planes into
    /// `self.frame` in NV12 / P010LE / NV16 / P210LE layout (Y plane
    /// direct copy + U/V byte-interleaved into the chroma plane).
    /// FFmpeg's QSV wrapper accepts the sysmem semi-planar surface
    /// directly and uploads it onto an `mfxFrameSurface1` GPU surface
    /// internally, so there's no `hw_frames_ctx` / `av_hwframe_transfer_data`
    /// dance — `self.frame` is consumed by `avcodec_send_frame` exactly
    /// like the SW backends do, just with the matching pix_fmt the
    /// encoder advertises in its `pix_fmts` list.
    ///
    /// Same per-call shape as `encode_frame_vaapi`. In synchronous mode
    /// (`async_depth <= 1`) it writes directly into `self.frame` (the
    /// encoder-input frame, allocated at open time with
    /// `av_frame_get_buffer` against the `nv12` / `p010le` pix_fmt the
    /// QSV branch installed on the codec context). In pipelined mode
    /// (`async_depth > 1`) it rotates through `self.qsv_ring` instead —
    /// in vendored n9.0.3 qsvenc copies every sysmem submission (see
    /// the `qsv_ring` field doc), so the rotation is defence-in-depth
    /// for a future FFmpeg where the zero-copy submit branch becomes
    /// reachable and the encoder holds refs to in-flight frames.
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_frame_qsv(
        &mut self,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        hh: usize,
        ww: usize,
        pts: Option<i64>,
    ) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let h = self.height as usize;
        let w = self.width as usize;

        let frame = if self.qsv_ring.is_empty() {
            self.frame
        } else {
            let f = self.qsv_ring[self.qsv_ring_idx];
            self.qsv_ring_idx = (self.qsv_ring_idx + 1) % self.qsv_ring.len();
            // Never fires in vendored n9.0.3 (qsvenc copies every
            // submission, holds no ref — slots stay writable). If a
            // future FFmpeg starts holding refs deeper than the ring's
            // slack, re-arm the slot with a fresh buffer instead of
            // scribbling over bytes the GPU is still reading.
            if av_frame_is_writable(f) == 0 {
                av_frame_unref(f);
                (*f).width = (*self.ctx).width;
                (*f).height = (*self.ctx).height;
                (*f).format = (*self.ctx).pix_fmt;
                let ret = av_frame_get_buffer(f, 32);
                if ret < 0 {
                    return Err(VideoEncoderError::AllocFrameBuffer(ret));
                }
            }
            f
        };

        if self.bit_depth == 8 {
            // 8-bit path: NV12 (4:2:0) or NV16 (4:2:2). Y plane is a
            // direct byte copy; chroma plane interleaves U + V bytes.
            // `hh` differentiates the two layouts: H/2 for 4:2:0,
            // H for 4:2:2.
            copy_plane(
                (*frame).data[0],
                (*frame).linesize[0],
                y,
                y_stride,
                h,
            );
            interleave_uv_8bit(
                (*frame).data[1],
                (*frame).linesize[1],
                u,
                u_stride,
                v,
                v_stride,
                ww,
                hh,
            );
        } else {
            // 10-bit path: P010LE (4:2:0) or P210LE (4:2:2). Same
            // low-10 → upper-10 shift the VAAPI 10-bit path uses.
            copy_plane_10bit_lo_to_hi(
                (*frame).data[0],
                (*frame).linesize[0],
                y,
                y_stride,
                h,
                w,
            );
            interleave_uv_10bit_lo_to_hi(
                (*frame).data[1],
                (*frame).linesize[1],
                u,
                u_stride,
                v,
                v_stride,
                ww,
                hh,
            );
        }

        (*frame).pts = pts.unwrap_or(self.frame_count);
        self.frame_count = (*frame).pts + 1;
        // qsvenc derives the surface PicStruct from these per-frame flags; an
        // interlaced session fed an unflagged frame codes it progressive
        // (and logs MFX_WRN_INCOMPATIBLE_VIDEO_PARAM).
        stamp_field_flags(frame, self.field_order);

        if self.force_idr_next {
            (*frame).pict_type = AVPictureType_AV_PICTURE_TYPE_I;
            self.force_idr_next = false;
        } else {
            (*frame).pict_type = AVPictureType_AV_PICTURE_TYPE_NONE;
        }

        self.send_frame_and_drain(frame)
    }

    /// VAAPI encode path: pack the caller's planar YUV planes into the
    /// sysmem `sw_frame` (NV12 / NV16 / P010LE / P210LE layout — Y
    /// plane direct copy, U/V planes byte-interleaved into the chroma
    /// plane), pull a fresh VAAPI surface from the pool via
    /// `av_hwframe_get_buffer`, upload via `av_hwframe_transfer_data`,
    /// and send the HW frame to the encoder. AMD VCN (radeonsi) and
    /// Intel iHD both follow this pattern; the surface stays
    /// GPU-resident through the encode.
    ///
    /// 8-bit and 10-bit paths differ only in the per-sample width and
    /// (for 10-bit) the upper-10-bit shift libavutil's P010 / P210
    /// formats expect — `YUV420P10LE` / `YUV422P10LE` source samples
    /// store valid bits in the lower 10 of a 16-bit word, P010 / P210
    /// surfaces expect them in the upper 10 (the lower 6 zeroed).
    // Takes `encode_frame`'s AVFrame-shaped plane/stride args, like its siblings.
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_frame_vaapi(
        &mut self,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        hh: usize,
        ww: usize,
        pts: Option<i64>,
    ) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let h = self.height as usize;
        let w = self.width as usize;

        if self.bit_depth == 8 {
            // 8-bit path: NV12 (4:2:0) or NV16 (4:2:2). Y plane is a
            // direct byte copy; chroma plane interleaves U + V bytes.
            // `hh` differentiates the two layouts: H/2 for 4:2:0,
            // H for 4:2:2 (chroma_height varies; chroma_width is W/2
            // for both).
            copy_plane(
                (*self.sw_frame).data[0],
                (*self.sw_frame).linesize[0],
                y,
                y_stride,
                h,
            );
            interleave_uv_8bit(
                (*self.sw_frame).data[1],
                (*self.sw_frame).linesize[1],
                u,
                u_stride,
                v,
                v_stride,
                ww,
                hh,
            );
        } else {
            // 10-bit path: P010LE (4:2:0) or P210LE (4:2:2). Y plane
            // is a 16-bit-per-sample copy with the low-10 → upper-10
            // shift; chroma plane interleaves 16-bit U + V samples
            // with the same shift.
            copy_plane_10bit_lo_to_hi(
                (*self.sw_frame).data[0],
                (*self.sw_frame).linesize[0],
                y,
                y_stride,
                h,
                w,
            );
            interleave_uv_10bit_lo_to_hi(
                (*self.sw_frame).data[1],
                (*self.sw_frame).linesize[1],
                u,
                u_stride,
                v,
                v_stride,
                ww,
                hh,
            );
        }

        let frame_pts = pts.unwrap_or(self.frame_count);
        self.frame_count = frame_pts + 1;
        (*self.sw_frame).pts = frame_pts;

        // Release any prior VAAPI surface ref the encoder no longer
        // needs (the encoder retains its own ref for in-flight frames),
        // then pull a fresh surface from the hw_frames pool. ENOMEM
        // here means the pool is exhausted — caller should reduce
        // concurrent in-flight frames or increase pool_size at open.
        av_frame_unref(self.frame);
        let ret = av_hwframe_get_buffer(self.hw_frames_ref, self.frame, 0);
        if ret < 0 {
            return Err(VideoEncoderError::AllocFrameBuffer(ret));
        }

        // Upload sysmem NV12 → VAAPI surface. Format must match
        // hw_frames_ctx.sw_format (set to NV12 at open time); FFmpeg
        // returns EINVAL otherwise — `av_hwframe_transfer_data` does
        // NOT do format conversion, so we packed NV12 explicitly above.
        let ret = av_hwframe_transfer_data(self.frame, self.sw_frame, 0);
        if ret < 0 {
            return Err(VideoEncoderError::SendFrame(ret));
        }

        (*self.frame).pts = frame_pts;
        stamp_field_flags(self.frame, self.field_order);
        if self.force_idr_next {
            (*self.frame).pict_type = AVPictureType_AV_PICTURE_TYPE_I;
            self.force_idr_next = false;
        } else {
            (*self.frame).pict_type = AVPictureType_AV_PICTURE_TYPE_NONE;
        }

        self.send_and_receive()
    }

    /// Flush the encoder — drain any buffered frames at end of stream.
    pub fn flush(&mut self) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        unsafe {
            let ret = avcodec_send_frame(self.ctx, std::ptr::null());
            // EAGAIN (-11) and EOF (-541478725) are expected during drain;
            // anything else is an error.
            if ret < 0 && ret != -11 && ret != -541_478_725 {
                return Err(VideoEncoderError::SendFrame(ret));
            }
            self.drain_packets()
        }
    }

    unsafe fn send_and_receive(&mut self) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        self.send_frame_and_drain(self.frame)
    }

    /// Submit `frame` (which may be `self.frame` or a `qsv_ring` slot)
    /// and drain every packet the encoder has ready. In QSV pipelined
    /// mode the first `async_depth - 1` submissions legitimately drain
    /// zero packets while the pipeline fills; callers already handle
    /// empty results (warm-up contract).
    unsafe fn send_frame_and_drain(
        &mut self,
        frame: *mut AVFrame,
    ) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let ret = avcodec_send_frame(self.ctx, frame);
        if ret < 0 {
            return Err(VideoEncoderError::SendFrame(ret));
        }
        self.drain_packets()
    }

    unsafe fn drain_packets(&mut self) -> Result<Vec<EncodedVideoFrame>, VideoEncoderError> {
        let mut out = Vec::new();
        loop {
            av_packet_unref(self.packet);
            let ret = avcodec_receive_packet(self.ctx, self.packet);
            if ret < 0 {
                // EAGAIN / EOF — no more packets available right now.
                break;
            }
            let data = std::slice::from_raw_parts(
                (*self.packet).data,
                (*self.packet).size as usize,
            )
            .to_vec();
            let keyframe = ((*self.packet).flags & AV_PKT_FLAG_KEY as i32) != 0;
            out.push(EncodedVideoFrame {
                data,
                pts: (*self.packet).pts,
                dts: (*self.packet).dts,
                keyframe,
            });
        }
        Ok(out)
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        unsafe {
            if !self.packet.is_null() {
                av_packet_free(&mut self.packet);
            }
            if !self.frame.is_null() {
                av_frame_free(&mut self.frame);
            }
            if !self.sw_frame.is_null() {
                av_frame_free(&mut self.sw_frame);
            }
            for slot in self.qsv_ring.iter_mut() {
                if !slot.is_null() {
                    av_frame_free(slot);
                }
            }
            if !self.ctx.is_null() {
                // `avcodec_free_context` unrefs `hw_device_ctx` and
                // `hw_frames_ctx` that the codec owned; our parallel
                // `hw_frames_ref` ref is released next.
                avcodec_free_context(&mut self.ctx);
            }
            if !self.hw_frames_ref.is_null() {
                av_buffer_unref(&mut self.hw_frames_ref);
            }
            // `vaapi_device: Option<VaapiDevice>` drops here naturally,
            // releasing the last AVHWDeviceContext ref.
        }
    }
}

impl std::fmt::Debug for VideoEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoEncoder")
            .field("codec", &self.codec)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fps_num", &self.fps_num)
            .field("fps_den", &self.fps_den)
            .finish()
    }
}

/// Copy a 10-bit Y plane from `YUV420P10LE` / `YUV422P10LE` source
/// (16-bit samples, valid bits in the LOWER 10) into a P010LE / P210LE
/// destination (16-bit samples, valid bits in the UPPER 10) — i.e. one
/// `u16 << 6` per sample.
///
/// `width_samples` is the luma plane width in samples (one sample = 2
/// bytes both source and destination). The destination's `dst_stride`
/// is in bytes — typically `width_samples * 2` plus libavutil
/// alignment padding.
///
/// Per-sample throughput is the v1 implementation (no SIMD); broadcast
/// 1080p30 at 10-bit is well under 100 MB/s and stays inside the
/// `block_in_place` worker without touching the reactor.
unsafe fn copy_plane_10bit_lo_to_hi(
    dst: *mut u8,
    dst_stride: i32,
    src: &[u8],
    src_stride: usize,
    rows: usize,
    width_samples: usize,
) {
    let dst_stride = dst_stride as usize;
    for r in 0..rows {
        let dst_row = dst.add(r * dst_stride) as *mut u16;
        let src_row = src.as_ptr().add(r * src_stride) as *const u16;
        for c in 0..width_samples {
            let s = src_row.add(c).read_unaligned();
            dst_row.add(c).write_unaligned(s << 6);
        }
    }
}

/// Pack two 10-bit chroma planes (`u`, `v` — `YUV420P10LE` /
/// `YUV422P10LE` layout, valid bits in the LOWER 10 of a 16-bit word)
/// into P010LE / P210LE chroma layout — `[U0, V0, U1, V1, …]`
/// 16-bit-interleaved, with each sample shifted left by 6 to land its
/// valid bits in the UPPER 10 bits as the P010 / P210 surface formats
/// expect.
///
/// `width_chroma` is the chroma plane width in *samples* (luma width
/// divided by 2 for both 4:2:0 and 4:2:2 — VAAPI's
/// horizontal-subsampling shape). `rows` is the chroma plane height
/// (`H/2` for 4:2:0, `H` for 4:2:2).
// Raw AVFrame plane pointer + linesize alongside the source planes/strides.
#[allow(clippy::too_many_arguments)]
unsafe fn interleave_uv_10bit_lo_to_hi(
    dst: *mut u8,
    dst_stride: i32,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width_chroma: usize,
    rows: usize,
) {
    let dst_stride = dst_stride as usize;
    for r in 0..rows {
        let dst_row = dst.add(r * dst_stride) as *mut u16;
        let u_row = u.as_ptr().add(r * u_stride) as *const u16;
        let v_row = v.as_ptr().add(r * v_stride) as *const u16;
        for c in 0..width_chroma {
            let us = u_row.add(c).read_unaligned();
            let vs = v_row.add(c).read_unaligned();
            dst_row.add(c * 2).write_unaligned(us << 6);
            dst_row.add(c * 2 + 1).write_unaligned(vs << 6);
        }
    }
}

/// Pack two single-byte planes (`u`, `v`) into NV12 / NV16 chroma
/// layout — `[U0, V0, U1, V1, …]` byte-interleaved, one row at a time.
///
/// `dst` is the chroma plane (`AVFrame.data[1]`), `dst_stride` its
/// linesize (typically `width` bytes — full luma width because U+V
/// alternate at half width × 2 bytes-per-pair). `width_chroma` is the
/// chroma plane width in samples (luma width / 2) and `rows` the
/// chroma plane height (`H/2` for NV12 4:2:0, `H` for NV16 4:2:2).
///
/// 8-bit only — the 10-bit P010 / P210 path lives in
/// [`interleave_uv_10bit_lo_to_hi`].
// Raw AVFrame plane pointer + linesize alongside the source planes/strides.
#[allow(clippy::too_many_arguments)]
unsafe fn interleave_uv_8bit(
    dst: *mut u8,
    dst_stride: i32,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width_chroma: usize,
    rows: usize,
) {
    let dst_stride = dst_stride as usize;
    for r in 0..rows {
        let dst_row = dst.add(r * dst_stride);
        let u_row = u.as_ptr().add(r * u_stride);
        let v_row = v.as_ptr().add(r * v_stride);
        for c in 0..width_chroma {
            *dst_row.add(c * 2) = *u_row.add(c);
            *dst_row.add(c * 2 + 1) = *v_row.add(c);
        }
    }
}

/// Copy `rows` rows from `src` (with `src_stride` bytes per row, contiguous)
/// into `dst` (with `dst_stride` bytes per row — may be larger than
/// `src_stride` due to libavutil alignment). Copies only the useful
/// `min(src_stride, dst_stride)` bytes per row.
unsafe fn copy_plane(
    dst: *mut u8,
    dst_stride: i32,
    src: &[u8],
    src_stride: usize,
    rows: usize,
) {
    let dst_stride = dst_stride as usize;
    let width = dst_stride.min(src_stride);
    for r in 0..rows {
        let dst_row = dst.add(r * dst_stride);
        let src_row = src.as_ptr().add(r * src_stride);
        std::ptr::copy_nonoverlapping(src_row, dst_row, width);
    }
}

fn parse_color_primaries(s: &str) -> Option<AVColorPrimaries> {
    match s {
        "" => None,
        "bt709" => Some(AVColorPrimaries_AVCOL_PRI_BT709),
        "bt2020" => Some(AVColorPrimaries_AVCOL_PRI_BT2020),
        "smpte170m" => Some(AVColorPrimaries_AVCOL_PRI_SMPTE170M),
        "smpte240m" => Some(AVColorPrimaries_AVCOL_PRI_SMPTE240M),
        "bt470m" => Some(AVColorPrimaries_AVCOL_PRI_BT470M),
        "bt470bg" => Some(AVColorPrimaries_AVCOL_PRI_BT470BG),
        _ => None,
    }
}

fn parse_color_transfer(s: &str) -> Option<AVColorTransferCharacteristic> {
    match s {
        "" => None,
        "bt709" => Some(AVColorTransferCharacteristic_AVCOL_TRC_BT709),
        "smpte170m" => Some(AVColorTransferCharacteristic_AVCOL_TRC_SMPTE170M),
        "smpte2084" | "pq" => Some(AVColorTransferCharacteristic_AVCOL_TRC_SMPTE2084),
        "arib-std-b67" | "hlg" => Some(AVColorTransferCharacteristic_AVCOL_TRC_ARIB_STD_B67),
        "bt2020-10" => Some(AVColorTransferCharacteristic_AVCOL_TRC_BT2020_10),
        "bt2020-12" => Some(AVColorTransferCharacteristic_AVCOL_TRC_BT2020_12),
        _ => None,
    }
}

fn parse_color_matrix(s: &str) -> Option<AVColorSpace> {
    match s {
        "" => None,
        "bt709" => Some(AVColorSpace_AVCOL_SPC_BT709),
        "bt2020nc" => Some(AVColorSpace_AVCOL_SPC_BT2020_NCL),
        "bt2020c" => Some(AVColorSpace_AVCOL_SPC_BT2020_CL),
        "smpte170m" => Some(AVColorSpace_AVCOL_SPC_SMPTE170M),
        "smpte240m" => Some(AVColorSpace_AVCOL_SPC_SMPTE240M),
        _ => None,
    }
}

fn parse_color_range(s: &str) -> Option<AVColorRange> {
    match s {
        "" => None,
        "tv" | "limited" | "mpeg" => Some(AVColorRange_AVCOL_RANGE_MPEG),
        "pc" | "full" | "jpeg" => Some(AVColorRange_AVCOL_RANGE_JPEG),
        _ => None,
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Every spelling `VideoProfile::as_str` can produce, so a new profile
    /// variant cannot be added without a decision being taken here.
    const ALL_PROFILE_SPELLINGS: &[&str] = &[
        "baseline",
        "main",
        "high",
        "high10",
        "high422",
        "high444",
        "main10",
        "main422-10",
        "main422-10-intra",
    ];

    #[test]
    fn rkmpp_profiles_become_profile_idc_digits() {
        // h264_rkmpp / hevc_rkmpp declare no private `profile` option, so the
        // name lands on AVCodecContext's integer one, where a word is an
        // expression-evaluator error and EINVAL out of `avcodec_open2`.
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::H264Rkmpp, "baseline"),
            Some("66")
        );
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::H264Rkmpp, "main"),
            Some("77")
        );
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::H264Rkmpp, "high"),
            Some("100")
        );
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::HevcRkmpp, "main"),
            Some("1")
        );
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::HevcRkmpp, "main10"),
            Some("2")
        );
    }

    #[test]
    fn rkmpp_never_forwards_a_name_its_integer_option_would_reject() {
        // The failure this mapping exists to prevent is not specific to the
        // three spellings it translates: any word reaching the generic
        // integer option produces the same opaque EINVAL. So an unmapped
        // name must be dropped, never passed through.
        for codec in [VideoEncoderCodec::H264Rkmpp, VideoEncoderCodec::HevcRkmpp] {
            for spelling in ALL_PROFILE_SPELLINGS {
                match translate_profile_for_backend(codec, spelling) {
                    None => {}
                    Some(v) => assert!(
                        v.bytes().all(|b| b.is_ascii_digit()),
                        "{codec:?} would send profile={v:?} for {spelling:?}, \
                         which is not a profile_idc the integer option can parse"
                    ),
                }
            }
        }
    }

    #[test]
    fn every_other_backend_still_gets_a_profile() {
        // Only RKMPP drops one; a `None` anywhere else would silently stop
        // sending a profile operators had configured.
        for codec in [
            VideoEncoderCodec::X264,
            VideoEncoderCodec::X265,
            VideoEncoderCodec::H264Nvenc,
            VideoEncoderCodec::HevcNvenc,
            VideoEncoderCodec::H264Qsv,
            VideoEncoderCodec::HevcQsv,
            VideoEncoderCodec::H264Vaapi,
            VideoEncoderCodec::HevcVaapi,
        ] {
            for spelling in ALL_PROFILE_SPELLINGS {
                assert!(
                    translate_profile_for_backend(codec, spelling).is_some(),
                    "{codec:?} dropped profile {spelling:?}"
                );
            }
        }
    }

    #[test]
    fn x264_x265_keep_their_own_spellings_and_hw_gets_ffmpeg_canonical() {
        // x264 / x265 route `profile` through their own param-apply tables.
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::X265, "main422-10-intra"),
            Some("main422-10-intra")
        );
        // The libavcodec HEVC backends carry 4:2:2 10-bit under Rext.
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::HevcVaapi, "main422-10"),
            Some("rext")
        );
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::HevcQsv, "main422-10-intra"),
            Some("rext")
        );
        // Names that already match FFmpeg's canonical spelling pass through.
        assert_eq!(
            translate_profile_for_backend(VideoEncoderCodec::H264Nvenc, "high"),
            Some("high")
        );
    }

    #[test]
    fn open_without_feature_returns_disabled() {
        // On a build without the corresponding feature flag, every
        // backend must fail with `EncoderDisabled` before attempting
        // any FFmpeg calls.
        if !cfg!(feature = "video-encoder-x264") {
            let cfg = VideoEncoderConfig {
                codec: VideoEncoderCodec::X264,
                ..Default::default()
            };
            assert!(matches!(
                VideoEncoder::open(&cfg),
                Err(VideoEncoderError::EncoderDisabled(VideoEncoderCodec::X264))
            ));
        }
        if !cfg!(feature = "video-encoder-x265") {
            let cfg = VideoEncoderConfig {
                codec: VideoEncoderCodec::X265,
                ..Default::default()
            };
            assert!(matches!(
                VideoEncoder::open(&cfg),
                Err(VideoEncoderError::EncoderDisabled(VideoEncoderCodec::X265))
            ));
        }
    }

    #[test]
    fn zero_dimensions_rejected() {
        let cfg = VideoEncoderConfig {
            codec: VideoEncoderCodec::X264,
            width: 0,
            ..Default::default()
        };
        assert!(VideoEncoder::open(&cfg).is_err());
    }

    #[test]
    fn zero_framerate_rejected() {
        let cfg = VideoEncoderConfig {
            codec: VideoEncoderCodec::X264,
            fps_num: 0,
            ..Default::default()
        };
        assert!(VideoEncoder::open(&cfg).is_err());
    }

    /// QSV pipelined submission (`async_depth = 4`): every input frame
    /// must come out exactly once with its PTS preserved — the input
    /// ring rotation must not drop, duplicate, or corrupt in-flight
    /// frames, and `flush()` must drain the pipeline tail.
    ///
    /// Needs working Intel QSV hardware at runtime; skips (with a log
    /// line) when `open` fails so CI hosts without an iGPU stay green.
    #[cfg(feature = "video-encoder-qsv")]
    #[test]
    fn qsv_pipelined_encode_emits_every_frame_once() {
        let cfg = VideoEncoderConfig {
            codec: VideoEncoderCodec::H264Qsv,
            width: 320,
            height: 240,
            fps_num: 50,
            fps_den: 1,
            time_base_num: 0,
            time_base_den: 0,
            bitrate_kbps: 1000,
            gop_size: 25,
            async_depth: 4,
            ..Default::default()
        };
        let mut enc = match VideoEncoder::open(&cfg) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("QSV unavailable on this host ({e:?}); skipping");
                return;
            }
        };

        let n_frames = 24usize;
        let mut got_pts = Vec::new();
        let mut warmup_empties = 0usize;
        for i in 0..n_frames {
            // Distinct luma per frame so a buffer-reuse bug would show
            // up as encoder-side corruption rather than identical input.
            let y = vec![(i as u8).wrapping_mul(10); 320 * 240];
            let u = vec![128u8; 160 * 120];
            let v = vec![128u8; 160 * 120];
            let out = enc
                .encode_frame(&y, 320, &u, 160, &v, 160, Some(i as i64 * 1800))
                .expect("encode");
            if out.is_empty() && got_pts.is_empty() {
                warmup_empties += 1;
            }
            for f in &out {
                assert!(!f.data.is_empty(), "encoded frame must carry bitstream");
            }
            got_pts.extend(out.iter().map(|f| f.pts));
        }
        got_pts.extend(enc.flush().expect("flush").iter().map(|f| f.pts));

        got_pts.sort_unstable();
        let expect: Vec<i64> = (0..n_frames as i64).map(|i| i * 1800).collect();
        assert_eq!(
            got_pts, expect,
            "every submitted frame must come out exactly once with its PTS"
        );
        // The pipeline should actually pipeline: at least one early
        // submission returns no packet while the fifo fills.
        assert!(
            warmup_empties >= 1,
            "async_depth=4 should defer the first packet past the first submit"
        );
    }

    /// Manual 2160p hevc_qsv throughput comparison: synchronous
    /// (async_depth=1) vs pipelined (async_depth=4). Run with:
    ///
    /// ```sh
    /// cargo test --release -p video-engine --features video-encoder-qsv \
    ///   qsv_4k_throughput -- --ignored --nocapture
    /// ```
    ///
    /// Ignored by default — it needs Intel QSV hardware, takes seconds,
    /// and asserts only that the pipelined run is not slower (the real
    /// pass criterion — ≈ wire rate for 2160p50 — is read from the
    /// printed numbers and verified live on the ST 2110 rig).
    #[cfg(feature = "video-encoder-qsv")]
    #[test]
    #[ignore]
    fn qsv_4k_throughput_sync_vs_pipelined() {
        const W: usize = 3840;
        const H: usize = 2160;
        let y = vec![100u8; W * H];
        let u = vec![128u8; (W / 2) * (H / 2)];
        let v = vec![128u8; (W / 2) * (H / 2)];

        let run = |depth: u32| -> Option<f64> {
            let cfg = VideoEncoderConfig {
                codec: VideoEncoderCodec::HevcQsv,
                width: W as u32,
                height: H as u32,
                fps_num: 50,
                fps_den: 1,
                time_base_num: 0,
                time_base_den: 0,
                bitrate_kbps: 40_000,
                gop_size: 50,
                async_depth: depth,
                ..Default::default()
            };
            let mut enc = match VideoEncoder::open(&cfg) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("QSV unavailable ({e:?}); skipping");
                    return None;
                }
            };
            // Warm-up fills the pipeline + first-GOP rate-control churn.
            for i in 0..10i64 {
                let _ = enc.encode_frame(&y, W, &u, W / 2, &v, W / 2, Some(i)).unwrap();
            }
            let n = 100i64;
            let t0 = std::time::Instant::now();
            let mut out_frames = 0usize;
            for i in 10..10 + n {
                out_frames += enc
                    .encode_frame(&y, W, &u, W / 2, &v, W / 2, Some(i))
                    .unwrap()
                    .len();
            }
            out_frames += enc.flush().unwrap().len();
            let el = t0.elapsed().as_secs_f64();
            let fps = n as f64 / el;
            eprintln!(
                "hevc_qsv 2160p async_depth={depth}: {fps:.1} fps submit rate, {out_frames} frames drained in {el:.2}s"
            );
            Some(fps)
        };

        let Some(sync_fps) = run(1) else { return };
        let Some(piped_fps) = run(4) else { return };
        eprintln!("speedup: {:.2}x", piped_fps / sync_fps);
        assert!(
            piped_fps >= sync_fps * 0.95,
            "pipelined must not be slower: sync {sync_fps:.1} fps vs piped {piped_fps:.1} fps"
        );
    }

    #[test]
    fn field_order_refused_where_the_backend_cannot_code_fields() {
        // Refused before the build gate or any FFmpeg call, with its own
        // variant, so a resolver chain falls through (and the edge can tell
        // "cannot interlace" from "failed to open") on every build.
        for codec in [
            VideoEncoderCodec::X265,
            VideoEncoderCodec::HevcNvenc,
            VideoEncoderCodec::HevcQsv,
            VideoEncoderCodec::H264Vaapi,
            VideoEncoderCodec::HevcVaapi,
            VideoEncoderCodec::H264Rkmpp,
            VideoEncoderCodec::HevcRkmpp,
        ] {
            for order in [VideoFieldOrder::Tff, VideoFieldOrder::Bff] {
                let cfg = VideoEncoderConfig {
                    codec,
                    field_order: Some(order),
                    ..Default::default()
                };
                assert!(
                    matches!(
                        VideoEncoder::open(&cfg),
                        Err(VideoEncoderError::FieldCodingUnsupported(c)) if c == codec
                    ),
                    "{codec:?} {order:?}"
                );
            }
        }
    }

    #[test]
    fn sample_aspect_ratio_is_validated_and_reduced() {
        assert_eq!(reduce_sar(128, 90).unwrap(), (64, 45));
        assert_eq!(reduce_sar(16, 11).unwrap(), (16, 11));
        assert_eq!(reduce_sar(1, 1).unwrap(), (1, 1));
        assert!(reduce_sar(0, 1).is_err());
        assert!(reduce_sar(4, 0).is_err());
        assert!(reduce_sar(65_537, 65_539).is_err(), "does not fit u16 once reduced");
        assert_eq!(reduce_sar(65_535 * 2, 2).unwrap(), (65_535, 1));
        // And the open path refuses a zero term on every build.
        let cfg = VideoEncoderConfig {
            sample_aspect_ratio: Some((0, 1)),
            ..Default::default()
        };
        assert!(matches!(
            VideoEncoder::open(&cfg),
            Err(VideoEncoderError::InvalidInput(_))
        ));
    }

    /// Encode `n` frames of a moving luma ramp with x264 (in-band headers)
    /// and return the Annex B packets.
    #[cfg(feature = "video-encoder-x264")]
    fn x264_packets(cfg: &VideoEncoderConfig, n: usize) -> Vec<EncodedVideoFrame> {
        let mut enc = VideoEncoder::open(cfg).expect("open x264");
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        let mut out = Vec::new();
        for i in 0..n {
            let y: Vec<u8> = (0..w * h).map(|p| ((p % w + p / w + i * 7) % 220 + 16) as u8).collect();
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            out.extend(enc.encode_frame(&y, w, &u, w / 2, &v, w / 2, None).expect("encode"));
        }
        out.extend(enc.flush().expect("flush"));
        out
    }

    /// `(interlaced, top_field_first, sample_aspect_ratio)` of one decoded
    /// frame.
    #[cfg(feature = "video-encoder-x264")]
    type FrameShape = (bool, bool, Option<(u32, u32)>);

    /// Decode Annex B packets and return each decoded frame's
    /// [`FrameShape`].
    #[cfg(feature = "video-encoder-x264")]
    fn decoded_field_flags(packets: &[EncodedVideoFrame]) -> Vec<FrameShape> {
        use crate::decoder::VideoDecoder;
        use video_codec::VideoCodec;
        let mut dec = VideoDecoder::open(VideoCodec::H264).unwrap();
        let mut out = Vec::new();
        let drain = |dec: &mut VideoDecoder, out: &mut Vec<_>| {
            while let Ok(f) = dec.receive_frame() {
                out.push((f.is_interlaced(), f.top_field_first(), f.sample_aspect_ratio()));
            }
        };
        for p in packets {
            dec.send_packet(&p.data).unwrap();
            drain(&mut dec, &mut out);
        }
        dec.send_flush().unwrap();
        drain(&mut dec, &mut out);
        out
    }

    #[cfg(feature = "video-encoder-x264")]
    fn interlace_cfg(order: Option<VideoFieldOrder>) -> VideoEncoderConfig {
        VideoEncoderConfig {
            codec: VideoEncoderCodec::X264,
            width: 320,
            height: 240,
            fps_num: 25,
            fps_den: 1,
            bitrate_kbps: 800,
            gop_size: 25,
            global_header: false,
            field_order: order,
            ..Default::default()
        }
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_field_order_codes_mbaff_with_pic_struct() {
        for order in [VideoFieldOrder::Tff, VideoFieldOrder::Bff] {
            let packets = x264_packets(&interlace_cfg(Some(order)), 6);
            let sps = crate::h264_sps::find_h264_sps(&packets[0].data).expect("in-band SPS");
            // frame_mbs_only_flag = 0 + MBAFF: the stream codes fields.
            assert!(!sps.frame_mbs_only, "{order:?}: frame_mbs_only_flag must be 0");
            assert!(sps.mb_adaptive_frame_field, "{order:?}: libx264 interlace is MBAFF");
            // pic_struct in the picture-timing SEI tells the IRD to display
            // two fields in order. libx264 turns it on for interlaced by
            // itself; this pins that for the x264 build the release links.
            assert!(sps.pic_struct_present, "{order:?}: pic_struct_present_flag");
            assert_eq!((sps.width, sps.height), (320, 240));

            let frames = decoded_field_flags(&packets);
            assert_eq!(frames.len(), 6);
            for (interlaced, tff, _) in frames {
                assert!(interlaced, "{order:?}: decoder must see interlaced frames");
                assert_eq!(tff, order.is_top_field_first(), "{order:?}: field order");
            }
        }
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_progressive_default_is_unchanged() {
        let packets = x264_packets(&interlace_cfg(None), 4);
        let sps = crate::h264_sps::find_h264_sps(&packets[0].data).unwrap();
        assert!(sps.frame_mbs_only);
        assert!(!sps.pic_struct_present);
        assert_eq!(sps.sample_aspect_ratio, None, "no SAR asked for, none signalled");
        for (interlaced, _, sar) in decoded_field_flags(&packets) {
            assert!(!interlaced);
            assert_eq!(sar, None);
        }
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_cbr_interlaced_keeps_hrd_and_fields() {
        // CBR's `x264-params nal-hrd=cbr` and field coding must coexist.
        let cfg = VideoEncoderConfig {
            rate_control: VideoRateControl::Cbr,
            ..interlace_cfg(Some(VideoFieldOrder::Tff))
        };
        let packets = x264_packets(&cfg, 3);
        let sps = crate::h264_sps::find_h264_sps(&packets[0].data).unwrap();
        assert!(sps.nal_hrd_present, "nal-hrd=cbr survived");
        assert!(sps.pic_struct_present && !sps.frame_mbs_only, "field coding survived");
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_signals_sample_aspect_ratio() {
        for (asked, signalled) in [((64, 45), (64, 45)), ((128, 90), (64, 45)), ((16, 11), (16, 11))] {
            let cfg = VideoEncoderConfig {
                sample_aspect_ratio: Some(asked),
                ..interlace_cfg(None)
            };
            let enc = VideoEncoder::open(&cfg).unwrap();
            assert_eq!(enc.sample_aspect_ratio(), Some(signalled));
            drop(enc);
            let packets = x264_packets(&cfg, 2);
            let sps = crate::h264_sps::find_h264_sps(&packets[0].data).unwrap();
            assert_eq!(
                sps.sample_aspect_ratio.map(|(n, d)| (n as u32, d as u32)),
                Some(signalled),
                "VUI SAR for {asked:?}"
            );
            for (_, _, sar) in decoded_field_flags(&packets) {
                assert_eq!(sar, Some(signalled), "decoded frame SAR for {asked:?}");
            }
        }
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_global_header_extradata_carries_the_interlaced_sps() {
        let cfg = VideoEncoderConfig {
            global_header: true,
            sample_aspect_ratio: Some((64, 45)),
            ..interlace_cfg(Some(VideoFieldOrder::Tff))
        };
        let enc = VideoEncoder::open(&cfg).unwrap();
        let sps = crate::h264_sps::find_h264_sps(enc.extradata().expect("extradata")).unwrap();
        assert!(!sps.frame_mbs_only && sps.mb_adaptive_frame_field && sps.pic_struct_present);
        assert_eq!(sps.sample_aspect_ratio, Some((64, 45)));
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_field_order_follows_the_source_mid_stream() {
        let cfg = interlace_cfg(Some(VideoFieldOrder::Tff));
        let mut enc = VideoEncoder::open(&cfg).unwrap();
        assert_eq!(enc.field_order(), Some(VideoFieldOrder::Tff));
        let (w, h) = (320usize, 240usize);
        let u = vec![128u8; (w / 2) * (h / 2)];
        let mut packets = Vec::new();
        for i in 0..8 {
            if i == 4 {
                enc.set_frame_field_order(VideoFieldOrder::Bff).unwrap();
            }
            let y: Vec<u8> = (0..w * h).map(|p| ((p + i * 13) % 200 + 16) as u8).collect();
            packets.extend(enc.encode_frame(&y, w, &u, w / 2, &u, w / 2, None).unwrap());
        }
        packets.extend(enc.flush().unwrap());
        let tff: Vec<bool> = decoded_field_flags(&packets).iter().map(|f| f.1).collect();
        assert_eq!(tff, [true, true, true, true, false, false, false, false]);

        // Progressive is fixed at open.
        let mut prog = VideoEncoder::open(&interlace_cfg(None)).unwrap();
        assert!(prog.set_frame_field_order(VideoFieldOrder::Tff).is_err());
        assert_eq!(prog.field_order(), None);
    }

    /// An SD service switching from a 16:9 programme (64:45) to a 4:3 one
    /// (16:15), then to square pixels (1:1): libx264 re-signals each from
    /// the frame of the change — a forced IDR carries the new SPS
    /// at once (the GOP here is far longer than the clip) — and the frames
    /// before it keep the old ratio.
    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_sample_aspect_ratio_follows_the_source_mid_stream() {
        let cfg = VideoEncoderConfig {
            sample_aspect_ratio: Some((64, 45)),
            gop_size: 250,
            ..interlace_cfg(None)
        };
        let mut enc = VideoEncoder::open(&cfg).unwrap();
        let (w, h) = (320usize, 240usize);
        let u = vec![128u8; (w / 2) * (h / 2)];
        let mut packets = Vec::new();
        for i in 0..18 {
            if i == 6 {
                // Reduced on the way in, like the open-time ratio.
                assert!(enc.set_sample_aspect_ratio(Some((32, 30))).unwrap());
                assert_eq!(enc.sample_aspect_ratio(), Some((16, 15)));
            }
            if i == 12 {
                // A ratio once signalled cannot be withdrawn; 1:1 can.
                assert!(!enc.set_sample_aspect_ratio(None).unwrap());
                assert_eq!(enc.sample_aspect_ratio(), Some((16, 15)));
                assert!(enc.set_sample_aspect_ratio(Some((1, 1))).unwrap());
            }
            // Asking for what it already signals changes nothing.
            assert!(enc.set_sample_aspect_ratio(enc.sample_aspect_ratio()).unwrap());
            let y: Vec<u8> = (0..w * h).map(|p| ((p + i * 13) % 200 + 16) as u8).collect();
            packets.extend(enc.encode_frame(&y, w, &u, w / 2, &u, w / 2, None).unwrap());
        }
        packets.extend(enc.flush().unwrap());
        let sps: Vec<_> = packets
            .iter()
            .filter_map(|p| crate::h264_sps::find_h264_sps(&p.data))
            .map(|s| s.sample_aspect_ratio.map(|(n, d)| (n as u32, d as u32)))
            .collect();
        assert_eq!(sps, [Some((64, 45)), Some((16, 15)), Some((1, 1))], "one SPS per IDR, forced");
        let sar: Vec<_> = decoded_field_flags(&packets).iter().map(|f| f.2).collect();
        let want: Vec<_> = (0..18)
            .map(|i| match i {
                0..6 => Some((64, 45)),
                6..12 => Some((16, 15)),
                _ => Some((1, 1)),
            })
            .collect();
        assert_eq!(sar, want);
        assert!(enc.set_sample_aspect_ratio(Some((0, 1))).is_err(), "a zero term is refused");
    }

    /// Only libx264 re-signals a ratio changed after open; every other
    /// backend fixes it there, and says so rather than pretending.
    #[test]
    fn only_libx264_follows_a_sample_aspect_ratio_change() {
        for codec in [
            VideoEncoderCodec::X265,
            VideoEncoderCodec::H264Nvenc,
            VideoEncoderCodec::HevcNvenc,
            VideoEncoderCodec::H264Qsv,
            VideoEncoderCodec::HevcQsv,
            VideoEncoderCodec::H264Vaapi,
            VideoEncoderCodec::HevcVaapi,
            VideoEncoderCodec::H264Rkmpp,
            VideoEncoderCodec::HevcRkmpp,
        ] {
            assert!(!follows_sample_aspect_ratio(codec), "{codec:?}");
        }
        assert!(follows_sample_aspect_ratio(VideoEncoderCodec::X264));
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn interlaced_height_must_split_into_whole_chroma_fields() {
        let cfg = VideoEncoderConfig {
            height: 242,
            ..interlace_cfg(Some(VideoFieldOrder::Tff))
        };
        assert!(matches!(
            VideoEncoder::open(&cfg),
            Err(VideoEncoderError::InvalidInput(_))
        ));
        // Progressive 242 is fine, as before.
        assert!(VideoEncoder::open(&VideoEncoderConfig { height: 242, ..interlace_cfg(None) }).is_ok());
    }

    #[test]
    fn field_coding_probe() {
        use crate::probe::{probe_open_encoder_field_coding, ProbeError};
        for name in ["libx265", "hevc_nvenc", "h264_vaapi", "h264_rkmpp", "mjpeg", "nonsense"] {
            assert!(
                matches!(probe_open_encoder_field_coding(name), Err(ProbeError::NotCompiled)),
                "{name}"
            );
        }
        let x264 = probe_open_encoder_field_coding("libx264");
        if cfg!(feature = "video-encoder-x264") {
            assert!(x264.is_ok(), "libx264 always codes fields: {x264:?}");
        } else {
            assert!(matches!(x264, Err(ProbeError::NotCompiled)));
        }
        // Host-dependent: report, do not assert.
        for name in ["h264_nvenc", "h264_qsv"] {
            eprintln!("field-coding probe {name}: {:?}", probe_open_encoder_field_coding(name));
        }
    }

    #[cfg(feature = "video-encoder-x264")]
    #[test]
    fn x264_encodes_a_black_frame() {
        let cfg = VideoEncoderConfig {
            codec: VideoEncoderCodec::X264,
            width: 320,
            height: 240,
            fps_num: 25,
            fps_den: 1,
            time_base_num: 0,
            time_base_den: 0,
            bitrate_kbps: 500,
            gop_size: 25,
            ..Default::default()
        };
        let mut enc = VideoEncoder::open(&cfg).expect("open x264");

        // Black YUV: Y=0, U=V=128 (chroma neutral).
        let y = vec![0u8; 320 * 240];
        let u = vec![128u8; 160 * 120];
        let v = vec![128u8; 160 * 120];

        // Push several frames so the encoder emits at least one packet.
        let mut total = 0usize;
        for _ in 0..5 {
            let out = enc
                .encode_frame(&y, 320, &u, 160, &v, 160, None)
                .expect("encode");
            total += out.len();
        }
        let flushed = enc.flush().expect("flush");
        total += flushed.len();
        assert!(total > 0, "expected at least one encoded frame");
    }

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

    /// Whether this build carries `codec`'s `video-encoder-*` feature.
    fn built_with(codec: VideoEncoderCodec) -> bool {
        match codec {
            VideoEncoderCodec::X264 => cfg!(feature = "video-encoder-x264"),
            VideoEncoderCodec::X265 => cfg!(feature = "video-encoder-x265"),
            VideoEncoderCodec::H264Nvenc | VideoEncoderCodec::HevcNvenc => {
                cfg!(feature = "video-encoder-nvenc")
            }
            VideoEncoderCodec::H264Qsv | VideoEncoderCodec::HevcQsv => {
                cfg!(feature = "video-encoder-qsv")
            }
            VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi => {
                cfg!(feature = "video-encoder-vaapi")
            }
            VideoEncoderCodec::H264Rkmpp | VideoEncoderCodec::HevcRkmpp => {
                cfg!(feature = "video-encoder-rkmpp")
            }
        }
    }

    #[test]
    fn every_backend_that_honours_a_forced_keyframe_is_opened_for_an_idr() {
        // VAAPI's shared hardware-encode layer makes any `pict_type = I`
        // request an IDR by itself; every other backend that honours the
        // request needs its wrapper's option set at open, and RKMPP, which
        // ignores it, gets none.
        for codec in ALL_ENCODERS {
            let option = forced_idr_option(codec);
            if matches!(codec, VideoEncoderCodec::H264Vaapi | VideoEncoderCodec::HevcVaapi) {
                assert_eq!(option, None, "{codec:?}");
                assert!(codec.honours_forced_keyframe(), "{codec:?}");
            } else {
                assert_eq!(option.is_some(), codec.honours_forced_keyframe(), "{codec:?}");
            }
        }
    }

    /// `av_opt_set(ctx, name, "1", AV_OPT_SEARCH_CHILDREN)` on an allocated,
    /// unopened context of `codec` — 0 when `name` is one of its options.
    unsafe fn set_private_option(codec: VideoEncoderCodec, name: &str) -> i32 {
        /// `libavutil/opt.h`: search the codec's private options too.
        const AV_OPT_SEARCH_CHILDREN: i32 = 1;
        let encoder_name = std::ffi::CString::new(codec.ffmpeg_name()).unwrap();
        let encoder = avcodec_find_encoder_by_name(encoder_name.as_ptr());
        assert!(!encoder.is_null(), "{codec:?} is built in, but FFmpeg has no {codec}");
        let mut ctx = avcodec_alloc_context3(encoder);
        assert!(!ctx.is_null());
        let key = std::ffi::CString::new(name).unwrap();
        let val = std::ffi::CString::new("1").unwrap();
        let ret = av_opt_set(ctx.cast(), key.as_ptr(), val.as_ptr(), AV_OPT_SEARCH_CHILDREN);
        avcodec_free_context(&mut ctx);
        ret
    }

    /// Each `forced_idr_option` is a real private option of its encoder in
    /// the vendored FFmpeg. `avcodec_open2` leaves an option it does not know
    /// in the dictionary without a word, so a misspelling — NVENC and x26x say
    /// `forced-idr`, QSV `forced_idr` — would undo the fix silently. Needs no
    /// hardware: the context is allocated, never opened, so NVENC is checked
    /// on a host without an NVIDIA GPU.
    #[test]
    fn forced_idr_options_are_spelled_as_the_vendored_wrappers_spell_them() {
        let mut checked = Vec::new();
        for codec in ALL_ENCODERS {
            let Some(option) = forced_idr_option(codec) else { continue };
            if !built_with(codec) {
                continue;
            }
            let other = if option == "forced-idr" { "forced_idr" } else { "forced-idr" };
            // SAFETY: the helper allocates and frees its own context.
            let (ret, other_ret) =
                unsafe { (set_private_option(codec, option), set_private_option(codec, other)) };
            assert_eq!(ret, 0, "{codec} has no option {option:?}");
            assert!(other_ret < 0, "{codec} also takes {other:?}: the check proves nothing");
            checked.push(codec);
        }
        eprintln!("forced-IDR option spelling checked on {checked:?}");
    }

    /// The frame `force_next_keyframe` lands on.
    const FORCE_AT: i64 = 10;

    /// Whether a packet's first VCL NAL unit is an IDR: H.264 type 5, HEVC
    /// `IDR_W_RADL` (19) or `IDR_N_LP` (20). Also the NAL types, for the
    /// failure message.
    fn idr_nal_types(codec: VideoEncoderCodec, data: &[u8]) -> (bool, Vec<u8>) {
        let hevc = codec.family() == video_codec::VideoCodec::Hevc;
        let types: Vec<u8> = crate::h264_sps::annexb_nal_units(data)
            .filter_map(|n| n.first())
            .map(|b| if hevc { (b >> 1) & 0x3f } else { b & 0x1f })
            .collect();
        let idr = types.iter().any(|&t| if hevc { t == 19 || t == 20 } else { t == 5 });
        (idr, types)
    }

    /// One coded packet, as [`forced_keyframe_run`] reads it.
    #[derive(Clone)]
    struct CodedPacket {
        pts: i64,
        keyframe: bool,
        idr: bool,
        nal_types: Vec<u8>,
    }

    /// Encode 30 frames of a moving 320x240 ramp on `codec` (GOP 250,
    /// `b_frames` B-frames), forcing a keyframe before frame [`FORCE_AT`]
    /// when `force`. `None` when the backend does not open on this host.
    fn forced_keyframe_run(
        codec: VideoEncoderCodec,
        b_frames: u8,
        force: bool,
    ) -> Option<Vec<CodedPacket>> {
        let (w, h) = (320usize, 240usize);
        let cfg = VideoEncoderConfig {
            codec,
            width: w as u32,
            height: h as u32,
            fps_num: 25,
            fps_den: 1,
            bitrate_kbps: 800,
            gop_size: 250,
            max_b_frames: b_frames,
            // `zerolatency` is an x264 / x265 tune, and one without B-frames
            // (x265 refuses the open on both); NVENC refuses it outright (the
            // edge strips it per backend the same way).
            tune: if b_frames == 0
                && matches!(codec, VideoEncoderCodec::X264 | VideoEncoderCodec::X265)
            {
                "zerolatency".into()
            } else {
                String::new()
            },
            ..Default::default()
        };
        let mut enc = match VideoEncoder::open(&cfg) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("{codec} with {b_frames} B-frames does not open on this host ({e}); not checked");
                return None;
            }
        };
        let mut packets = Vec::new();
        for i in 0..30i64 {
            let y: Vec<u8> = (0..w * h)
                .map(|p| ((p % w + p / w + i as usize * 7) % 220 + 16) as u8)
                .collect();
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            if force && i == FORCE_AT {
                assert!(enc.force_next_keyframe(), "{codec} says it ignores the request");
            }
            let coded = enc.encode_frame(&y, w, &u, w / 2, &v, w / 2, Some(i));
            packets.extend(coded.expect("encode"));
        }
        packets.extend(enc.flush().expect("flush"));
        Some(
            packets
                .iter()
                .map(|p| {
                    let (idr, nal_types) = idr_nal_types(codec, &p.data);
                    CodedPacket { pts: p.pts, keyframe: p.keyframe, idr, nal_types }
                })
                .collect(),
        )
    }

    /// ffmpeg-video-rs#7: a forced keyframe must be an IDR, not the non-IDR
    /// intra picture NVENC codes without `forced-idr`, QSV's non-IDR I frame
    /// without `forced_idr`, or libx265's `TRAIL` I picture (no `forced-idr`)
    /// or CRA (open GOP). With and without B-frames, on every backend this
    /// build carries that opens on this host; the CPU encoders always open,
    /// so a build with them always checks them. NVENC needs an NVIDIA GPU and
    /// is skipped without one (its option is still checked above).
    #[test]
    fn a_forced_keyframe_is_an_idr_on_every_backend_that_honours_it() {
        let mut checked = Vec::new();
        for codec in ALL_ENCODERS {
            if !built_with(codec) || !codec.honours_forced_keyframe() {
                continue;
            }
            for b_frames in [0, 2] {
                let Some(unforced) = forced_keyframe_run(codec, b_frames, false) else {
                    continue;
                };
                let forced =
                    forced_keyframe_run(codec, b_frames, true).expect("opened a moment ago");
                let at = |run: &[CodedPacket], pts: i64| {
                    run.iter()
                        .find(|p| p.pts == pts)
                        .cloned()
                        .unwrap_or_else(|| panic!("{codec} bf={b_frames}: no packet for frame {pts}"))
                };
                let unforced = at(&unforced, FORCE_AT);
                assert!(
                    !unforced.idr,
                    "{codec} bf={b_frames}: frame {FORCE_AT} is an IDR unasked \
                     ({:?}), so this run proves nothing",
                    unforced.nal_types
                );
                let forced_frame = at(&forced, FORCE_AT);
                assert!(
                    forced_frame.idr,
                    "{codec} bf={b_frames}: the forced frame {FORCE_AT} is not an IDR: NAL types {:?}",
                    forced_frame.nal_types
                );
                assert!(
                    forced_frame.keyframe,
                    "{codec} bf={b_frames}: the forced IDR is not flagged a keyframe"
                );
                let next = at(&forced, FORCE_AT + 1);
                assert!(
                    !next.idr,
                    "{codec} bf={b_frames}: the request outlived its frame ({:?})",
                    next.nal_types
                );
                checked.push((codec, b_frames));
            }
        }
        for codec in [VideoEncoderCodec::X264, VideoEncoderCodec::X265] {
            for b_frames in [0, 2] {
                assert!(
                    !built_with(codec) || checked.contains(&(codec, b_frames)),
                    "{codec} with {b_frames} B-frames was not checked"
                );
            }
        }
        eprintln!("forced keyframe coded as an IDR on (backend, B-frames) {checked:?}");
    }

    /// libx265 is opened closed-GOP, so its natural keyframes are IDRs too —
    /// under x265's own open GOP, which FFmpeg's libx265 leaves on, every one
    /// after the first was a CRA.
    #[cfg(feature = "video-encoder-x265")]
    #[test]
    fn x265_codes_every_keyframe_as_an_idr() {
        for b_frames in [0u8, 2] {
            let cfg = VideoEncoderConfig {
                codec: VideoEncoderCodec::X265,
                width: 320,
                height: 240,
                fps_num: 25,
                fps_den: 1,
                bitrate_kbps: 800,
                gop_size: 10,
                max_b_frames: b_frames,
                tune: if b_frames == 0 { "zerolatency".into() } else { String::new() },
                ..Default::default()
            };
            let mut enc = VideoEncoder::open(&cfg).expect("open x265");
            let (w, h) = (320usize, 240usize);
            let mut packets = Vec::new();
            for i in 0..40usize {
                let y: Vec<u8> =
                    (0..w * h).map(|p| ((p % w + p / w + i * 7) % 220 + 16) as u8).collect();
                let c = vec![128u8; (w / 2) * (h / 2)];
                let coded = enc.encode_frame(&y, w, &c, w / 2, &c, w / 2, Some(i as i64));
                packets.extend(coded.expect("encode"));
            }
            packets.extend(enc.flush().expect("flush"));
            let keyframes: Vec<_> = packets.iter().filter(|p| p.keyframe).collect();
            assert!(
                keyframes.len() >= 3,
                "bf={b_frames}: {} keyframes in 40 frames at GOP 10",
                keyframes.len()
            );
            for p in keyframes {
                let (idr, types) = idr_nal_types(VideoEncoderCodec::X265, &p.data);
                assert!(
                    idr,
                    "bf={b_frames}: keyframe at pts {} is not an IDR: NAL types {types:?}",
                    p.pts
                );
            }
        }
    }
}
