//! VSOP87E series with a term-wise analytic velocity.
//!
//! The coefficient tables are copied verbatim from the `vsop87` crate 3.0.0
//! (Copyright (c) 2015-2016 Iban Eguia, MIT OR Apache-2.0), which keeps them
//! private and offers positions only. Each coordinate is
//! `Σₖ tᵏ Σᵢ aᵢ cos(bᵢ + cᵢ t)` with `t` in Julian millennia from J2000 TDB, so
//! its time derivative is `Σₖ (k tᵏ⁻¹ Sₖ − tᵏ Σᵢ aᵢ cᵢ sin(bᵢ + cᵢ t))`: one
//! pass over the terms gives the position and the exact velocity of the
//! series, where a central difference needs three passes.
//!
//! Positions sum the terms in the order the `vsop87` crate's AVX path does
//! (four-term blocks, then the remainder), so on an AVX host they are
//! bit-identical to `vsop87::vsop87e`.

#![allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::large_const_arrays
)]

mod earth;
mod jupiter;
mod mars;
mod mercury;
mod neptune;
mod saturn;
mod sun;
mod uranus;
mod venus;

/// Days per Julian millennium, the VSOP87 time unit.
const DAYS_PER_MILLENNIUM: f64 = 365_250.0;

/// One block of terms `Σ a cos(b + c t)`.
struct Terms {
    a: &'static [f64],
    b: &'static [f64],
    c: &'static [f64],
}

macro_rules! terms {
    ($table:expr) => {
        Terms {
            a: &$table[0],
            b: &$table[1],
            c: &$table[2],
        }
    };
}

/// The x, y and z series of one body, each a polynomial in `t` whose
/// coefficients are blocks of terms.
pub(super) struct Series {
    x: &'static [Terms],
    y: &'static [Terms],
    z: &'static [Terms],
}

macro_rules! series {
    ($m:ident, [$($x:ident),*], [$($y:ident),*], [$($z:ident),*]) => {
        Series {
            x: &[$(terms!($m::$x)),*],
            y: &[$(terms!($m::$y)),*],
            z: &[$(terms!($m::$z)),*],
        }
    };
}

pub(super) static SUN: Series = series!(
    sun,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static MERCURY: Series = series!(
    mercury,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static VENUS: Series = series!(
    venus,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static EARTH: Series = series!(
    earth,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static MARS: Series = series!(
    mars,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static JUPITER: Series = series!(
    jupiter,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static SATURN: Series = series!(
    saturn,
    [X0, X1, X2, X3, X4, X5],
    [Y0, Y1, Y2, Y3, Y4, Y5],
    [Z0, Z1, Z2, Z3, Z4]
);
pub(super) static URANUS: Series = series!(
    uranus,
    [X0, X1, X2, X3, X4],
    [Y0, Y1, Y2, Y3, Y4],
    [Z0, Z1, Z2]
);
pub(super) static NEPTUNE: Series = series!(
    neptune,
    [X0, X1, X2, X3, X4],
    [Y0, Y1, Y2, Y3, Y4],
    [Z0, Z1, Z2]
);

impl Series {
    /// Ecliptic J2000 position in AU at the TDB Julian date `jd_tdb`.
    pub(super) fn position(&self, jd_tdb: f64) -> [f64; 3] {
        let t = millennia(jd_tdb);
        let powers = powers(t);
        [self.x, self.y, self.z].map(|blocks| {
            let mut sum = blocks[0].sum_cos(t);
            for (k, block) in blocks.iter().enumerate().skip(1) {
                sum += block.sum_cos(t) * powers[k];
            }
            sum
        })
    }

    /// Ecliptic J2000 position (AU) and velocity (AU/day) at `jd_tdb`.
    pub(super) fn state(&self, jd_tdb: f64) -> ([f64; 3], [f64; 3]) {
        let t = millennia(jd_tdb);
        let powers = powers(t);
        let mut position = [0.0; 3];
        let mut velocity = [0.0; 3];
        for (axis, blocks) in [self.x, self.y, self.z].into_iter().enumerate() {
            let (s0, d0) = blocks[0].sum_cos_and_rate(t);
            let mut sum = s0;
            let mut rate = d0;
            for (k, block) in blocks.iter().enumerate().skip(1) {
                let (s, d) = block.sum_cos_and_rate(t);
                sum += s * powers[k];
                rate += k as f64 * s * powers[k - 1] + d * powers[k];
            }
            position[axis] = sum;
            velocity[axis] = rate / DAYS_PER_MILLENNIUM;
        }
        (position, velocity)
    }
}

impl Terms {
    /// `Σ a cos(b + c t)`.
    fn sum_cos(&self, t: f64) -> f64 {
        self.sum(|a, b, c| a * (b + c * t).cos())
    }

    /// `Σ a cos(b + c t)` (bit-identical to [`Self::sum_cos`]) and its
    /// derivative with respect to `t`, `−Σ a c sin(b + c t)`.
    fn sum_cos_and_rate(&self, t: f64) -> (f64, f64) {
        let mut rate = 0.0;
        let sum = self.sum(|a, b, c| {
            let (sin, cos) = (b + c * t).sin_cos();
            rate -= a * c * sin;
            a * cos
        });
        (sum, rate)
    }

    /// Sum `term(a, b, c)` over the block in the order the `vsop87` crate's
    /// AVX path does: four-term groups added left to right, the groups
    /// summed, then the remaining one to three terms added on.
    #[inline(always)]
    fn sum(&self, mut term: impl FnMut(f64, f64, f64) -> f64) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        let tail = a.len() / 4 * 4;
        let body = (0..tail)
            .step_by(4)
            .map(|i| {
                term(a[i], b[i], c[i])
                    + term(a[i + 1], b[i + 1], c[i + 1])
                    + term(a[i + 2], b[i + 2], c[i + 2])
                    + term(a[i + 3], b[i + 3], c[i + 3])
            })
            .sum::<f64>();
        let remainder = (tail..a.len())
            .map(|i| term(a[i], b[i], c[i]))
            .reduce(|sum, x| sum + x)
            .unwrap_or(0.0);
        body + remainder
    }
}

fn millennia(jd_tdb: f64) -> f64 {
    (jd_tdb - 2_451_545.0) / DAYS_PER_MILLENNIUM
}

/// `[1, t, t², t³, t⁴, t⁵]`, formed as the `vsop87` crate forms them.
fn powers(t: f64) -> [f64; 6] {
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let t5 = t2 * t3;
    [1.0, t, t2, t3, t4, t5]
}

#[cfg(test)]
mod tests {
    use super::*;

    type Reference = fn(f64) -> vsop87::RectangularCoordinates;

    fn bodies() -> [(&'static Series, Reference); 9] {
        [
            (&SUN, vsop87::vsop87e::sun),
            (&MERCURY, vsop87::vsop87e::mercury),
            (&VENUS, vsop87::vsop87e::venus),
            (&EARTH, vsop87::vsop87e::earth),
            (&MARS, vsop87::vsop87e::mars),
            (&JUPITER, vsop87::vsop87e::jupiter),
            (&SATURN, vsop87::vsop87e::saturn),
            (&URANUS, vsop87::vsop87e::uranus),
            (&NEPTUNE, vsop87::vsop87e::neptune),
        ]
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn positions_are_bit_identical_to_the_vsop87_crate() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        for (series, reference) in bodies() {
            for i in 0..200 {
                let jd = 2_415_100.5 + i as f64 * 273.123_4;
                let expected = reference(jd);
                let expected = [expected.x, expected.y, expected.z];
                let position = series.position(jd);
                let (state_position, _) = series.state(jd);
                for axis in 0..3 {
                    assert_eq!(position[axis].to_bits(), expected[axis].to_bits());
                    assert_eq!(state_position[axis].to_bits(), expected[axis].to_bits());
                }
            }
        }
    }

    #[test]
    fn velocity_matches_a_central_difference() {
        let h = 1e-2;
        for (series, _) in bodies() {
            for i in 0..50 {
                let jd = 2_415_100.5 + i as f64 * 1_091.7;
                let (_, velocity) = series.state(jd);
                let ahead = series.position(jd + h);
                let behind = series.position(jd - h);
                let speed = velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
                for axis in 0..3 {
                    let difference = (ahead[axis] - behind[axis]) / (2.0 * h);
                    assert!(
                        (velocity[axis] - difference).abs() < 1e-6 * speed + 1e-12,
                        "{axis}: {} vs {difference}",
                        velocity[axis]
                    );
                }
            }
        }
    }
}
