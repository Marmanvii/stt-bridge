//! WAV decoding for the TinyASR backend.

use hound::{SampleFormat, WavReader};
use std::io::Cursor;

pub const SAMPLE_RATE: u32 = 16_000;

#[derive(Clone, Debug, PartialEq)]
pub struct WavAudio {
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: u32,
}

impl WavAudio {
    pub fn duration(&self) -> f64 {
        let samples = self.channels.first().map(Vec::len).unwrap_or(0);
        samples as f64 / self.sample_rate.max(1) as f64
    }
}

/// Decode a 16-bit PCM, 16 kHz WAV into normalized mono channels.
pub fn decode_wav(bytes: &[u8]) -> Result<WavAudio, String> {
    let mut reader = WavReader::new(Cursor::new(bytes))
        .map_err(|err| format!("could not read WAV audio: {err}"))?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(format!(
            "TinyASR requires 16 kHz WAV audio; this clip is {} Hz",
            spec.sample_rate
        ));
    }
    if spec.sample_format != SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err("unsupported WAV encoding: TinyASR needs 16-bit PCM WAV".to_string());
    }
    let channel_count = spec.channels.max(1) as usize;
    let mut channels: Vec<Vec<f32>> = (0..channel_count).map(|_| Vec::new()).collect();
    for (index, sample) in reader.samples::<i16>().enumerate() {
        let sample = sample.map_err(|err| format!("could not read WAV audio: {err}"))?;
        channels[index % channel_count].push(sample as f32 / 32768.0);
    }
    if channels.iter().all(Vec::is_empty) {
        return Err("WAV audio has no samples".to_string());
    }
    Ok(WavAudio {
        channels,
        sample_rate: spec.sample_rate,
    })
}

/// Decode all channels. Used by the Deepgram-compatible `/v1/listen` route.
pub fn channels_16k(bytes: &[u8]) -> Result<Vec<Vec<f32>>, String> {
    Ok(decode_wav(bytes)?.channels)
}

/// Decode channel 0 only. Used by the OpenAI-compatible route.
pub fn mono_16k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    decode_wav(bytes)?
        .channels
        .into_iter()
        .next()
        .ok_or_else(|| "WAV audio has no channels".to_string())
}

#[cfg(test)]
mod tests {
    use super::{channels_16k, decode_wav, mono_16k};
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::io::Cursor;

    fn wav(channels: u16, rate: u32, samples: &[i16]) -> Vec<u8> {
        let spec = WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut out = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut out, spec).unwrap();
            for sample in samples {
                writer.write_sample(*sample).unwrap();
            }
            writer.finalize().unwrap();
        }
        out.into_inner()
    }

    #[test]
    fn decodes_mono_16k() {
        let bytes = wav(1, 16_000, &[0, 16_384, -16_384]);
        let audio = decode_wav(&bytes).unwrap();
        assert_eq!(audio.channels.len(), 1);
        assert_eq!(audio.channels[0].len(), 3);
        assert!((audio.channels[0][0]).abs() < 0.0001);
        assert!((audio.channels[0][1] - 0.5).abs() < 0.001);
        assert_eq!(mono_16k(&bytes).unwrap().len(), 3);
        assert!((audio.duration() - 3.0 / 16_000.0).abs() < 1e-9);
    }

    #[test]
    fn splits_stereo_channels() {
        let bytes = wav(2, 16_000, &[1, 2, 3, 4]);
        let channels = channels_16k(&bytes).unwrap();
        assert_eq!(channels.len(), 2);
        assert_eq!(channels[0].len(), 2);
        assert!(channels[0][0] < channels[1][0]);
        assert_eq!(mono_16k(&bytes).unwrap().len(), 2);
    }

    #[test]
    fn rejects_other_sample_rates() {
        let bytes = wav(1, 44_100, &[1, 2, 3]);
        let err = decode_wav(&bytes).unwrap_err();
        assert!(err.contains("16 kHz"), "{err}");
        assert!(err.contains("44100"), "{err}");
    }
}
