//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            // Tequila 94e3ef8: leave LARP_MIP_BIAS to the shared host policy.
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// `LARP_SECONDARY_MIP_BIAS`: include the console's secondary sampler LOD bias
/// (word 12) when building host samplers. Off unless set to `1`, `on`,
/// `true` or `yes`: added
/// to the title's own (already negative) bias it made fine repeating textures
/// alias into moire in motion (#3849), and what the console does with the
/// field is not confirmed yet.
fn secondary_bias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_opt_in(&ON, SECONDARY_MIP_BIAS, "secondary sampler mip bias")
}

/// The switch [`secondary_bias_enabled`] reads.
const SECONDARY_MIP_BIAS: &str = "LARP_SECONDARY_MIP_BIAS";

/// The distinct secondary biases the title has asked for, each logged once
/// with the primary bias it came with, so a log shows how far word 12 moves
/// the samplers whether or not it is applied. The title makes its samplers
/// once at start; past [`SEEN_MOST`] distinct values the rest go unlogged.
const SEEN_MOST: usize = 32;

fn note_secondary(primary: f32, secondary: f32, applied: bool) {
    static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    if secondary == 0.0 {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let bits = secondary.to_bits();
    if seen.len() >= SEEN_MOST || seen.contains(&bits) {
        return;
    }
    seen.push(bits);
    tracing::info!(
        primary,
        secondary,
        applied,
        result = level_bias(primary, secondary, applied),
        "sampler: the title gave a secondary LOD bias (word 12)"
    );
}

/// Secondary bias is signed 1.4. Combine the title fields before the
/// shared host policy runs, preserving a lone primary (including -0).
fn level_bias(primary: f32, secondary: f32, use_secondary: bool) -> f32 {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let primary = finite(primary);
    let secondary = if use_secondary {
        finite(secondary).clamp(-2.0, 31.0 / 16.0)
    } else {
        0.0
    };
    let sum = if secondary == 0.0 { primary } else { primary + secondary };
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    console_with(words, secondary_bias_enabled())
}

/// [`console`] with the secondary bias switch given, so tests don't depend
/// on the environment they run in.
fn console_with(words: &[u32; 27], use_secondary: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: {
            note_secondary(f(11), f(12), use_secondary);
            level_bias(f(11), f(12), use_secondary)
        },
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opted in (`LARP_SECONDARY_MIP_BIAS=1`), the words are combined
    /// before the shared host policy; by default `console` keeps the
    /// title's primary bias alone.
    #[test]
    fn combine_bias_words_before_host_policy() {
        let mut words = [0; 27];
        for (primary, secondary, expected) in [
            (0.0f32, -1.5f32, -1.5f32),
            (-0.25, -2.0, -2.25),
            (-0.0, -0.0, -0.0),
            (1.0, 31.0 / 16.0, 2.9375),
            (1.0, 3.0, 2.9375),
            (f32::NAN, -4.0, -2.0),
            (0.5, f32::INFINITY, 0.5),
            (f32::NEG_INFINITY, f32::NAN, 0.0),
            (15.0, 1.0, D3D12_MIP_LOD_BIAS_MAX),
            (-15.0, -2.0, D3D12_MIP_LOD_BIAS_MIN),
            (f32::MAX, 0.0, D3D12_MIP_LOD_BIAS_MAX),
        ] {
            words[11] = primary.to_bits();
            words[12] = secondary.to_bits();
            assert_eq!(console_with(&words, true).MipLODBias.to_bits(), expected.to_bits());
            assert_eq!(console_with(&words, false).MipLODBias.to_bits(), level_bias(primary, secondary, false).to_bits());
        }
    }

    #[test]
    fn the_secondary_bias_reads_its_documented_switch() {
        // The name the manifest's runtime-only list and the docs use.
        assert_eq!(SECONDARY_MIP_BIAS, "LARP_SECONDARY_MIP_BIAS");
    }

    #[test]
    fn disabled_secondary_bias_ignores_word_12_and_preserves_primary() {
        assert_eq!(level_bias(0.0, -1.5, false).to_bits(), 0.0f32.to_bits());
        assert_eq!(level_bias(-0.0, -1.5, false).to_bits(), (-0.0f32).to_bits());
        assert_eq!(level_bias(-0.25, -2.0, false).to_bits(), (-0.25f32).to_bits());
        assert_eq!(level_bias(f32::NAN, -2.0, false).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn console_passes_title_bias_to_the_shared_policy_unchanged() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
            words[1..=3].copy_from_slice(&filters);
            for bias in [-1.5f32, -0.0, 0.5] {
                words[11] = bias.to_bits();
                for secondary in [false, true] {
                    assert_eq!(console_with(&words, secondary).MipLODBias.to_bits(), words[11]);
                }
            }
        }
    }
}
