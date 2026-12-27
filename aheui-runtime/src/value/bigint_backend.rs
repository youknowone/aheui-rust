//! Operations [`super::bigint`] needs from the selected big-integer crate.

#[cfg(feature = "malachite-bigint")]
use malachite_bigint::BigInt;
#[cfg(all(feature = "num-bigint", not(feature = "malachite-bigint")))]
use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

pub type Big = BigInt;

pub fn big_from_i64(v: i64) -> Big {
    BigInt::from(v)
}

pub fn big_to_i64(b: &Big) -> Option<i64> {
    b.to_i64()
}

pub fn big_add(a: &Big, b: &Big) -> Big {
    a + b
}

pub fn big_sub(a: &Big, b: &Big) -> Big {
    a - b
}

pub fn big_mul(a: &Big, b: &Big) -> Big {
    a * b
}

/// Whether a truncating division of a bignum needs the floor correction, the
/// [`super::floor_correction_needed`] twin.
#[inline]
fn floor_correction_needed_big(r: &Big, b: &Big) -> bool {
    !r.is_zero() && (r.is_negative() != b.is_negative())
}

/// `a // b` for a non-zero `b`, floored. `rbigint.div` is `floordiv`, which is
/// `divmod`'s quotient; the backing crates' `/` truncates instead.
pub fn big_floor_div(a: &Big, b: &Big) -> Big {
    let q = a / b;
    if floor_correction_needed_big(&(a % b), b) {
        q - BigInt::from(1)
    } else {
        q
    }
}

/// `a % b` for a non-zero `b`, floored. `rbigint.mod` is `divmod`'s remainder.
pub fn big_floor_mod(a: &Big, b: &Big) -> Big {
    let r = a % b;
    if floor_correction_needed_big(&r, b) {
        r + b
    } else {
        r
    }
}

pub fn big_ge(a: &Big, b: &Big) -> bool {
    a >= b
}

pub fn big_from_dec_str(s: &str) -> Option<Big> {
    s.parse::<BigInt>().ok()
}

pub fn big_clone(b: &Big) -> Big {
    b.clone()
}

pub fn big_fmt(b: &Big, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}", b)
}
