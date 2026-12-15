//! Exact IEEE-754 BF16 and FP16 conversion utilities (zero dependencies).

#[repr(transparent)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct Bf16(pub u16);

impl Bf16 {
    pub const ZERO: Self = Self(0);

    /// Convert an IEEE-754 `f32` to `Bf16` using Round-to-Nearest-Even (RNE).
    #[inline]
    pub fn from_f32(x: f32) -> Self {
        if x.is_nan() {
            let bits = x.to_bits();
            return Self(((bits >> 16) as u16) | 0x0040);
        }
        let bits = x.to_bits();
        let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
        Self(((bits.wrapping_add(rounding_bias)) >> 16) as u16)
    }

    /// Convert `Bf16` back to IEEE-754 `f32`.
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// Convert an IEEE-754 binary16 (`u16`) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Convert an IEEE-754 binary16 (`u16`) directly to RNE-rounded `Bf16`.
#[inline]
pub fn f16_to_bf16(h: u16) -> Bf16 {
    Bf16::from_f32(f16_to_f32(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_rne_and_specials() {
        assert_eq!(Bf16::from_f32(0.0).to_bits_u16(), 0x0000);
        assert_eq!(Bf16::from_f32(-0.0).to_bits_u16(), 0x8000);
        assert_eq!(Bf16::from_f32(1.0).to_f32(), 1.0);
        assert_eq!(Bf16::from_f32(-2.5).to_f32(), -2.5);
        assert!(Bf16::from_f32(f32::INFINITY).to_f32().is_infinite());
        assert!(Bf16::from_f32(f32::NEG_INFINITY).to_f32().is_infinite());
        assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());

        // Exact half-way ties round to even LSB in BF16:
        // 1.0 in f32 is 0x3F80_0000 (LSB=0); halfway between 0x3F80 and 0x3F81 is 0x3F80_8000 -> rounds to even 0x3F80
        let tie_even = f32::from_bits(0x3F80_8000);
        assert_eq!(Bf16::from_f32(tie_even).0, 0x3F80);
        // Halfway between 0x3F81 and 0x3F82 is 0x3F81_8000 (LSB=1) -> rounds to even 0x3F82
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(Bf16::from_f32(tie_odd).0, 0x3F82);
    }

    #[test]
    fn test_f16_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        // Smallest positive f16 subnormal: 2^-24
        assert!((f16_to_f32(0x0001) - (2.0f32).powi(-24)).abs() < 1e-12);
        // Largest f16 normal: 65504.0
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E00).is_nan());
        assert_eq!(f16_to_bf16(0x3C00), Bf16::from_f32(1.0));
    }

    trait BitsHelper {
        fn to_bits_u16(self) -> u16;
    }
    impl BitsHelper for Bf16 {
        fn to_bits_u16(self) -> u16 {
            self.0
        }
    }
}
