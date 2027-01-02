//! Log-space helpers (probability.cpp). NaN stands for log(0).

#[inline]
pub fn eexp(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.exp() }
}

#[inline]
pub fn eln(x: f64) -> f64 {
    if x == 0.0 {
        f64::NAN
    } else if x > 0.0 {
        x.ln()
    } else {
        panic!("Negative value passed to natural log function.")
    }
}

#[inline]
pub fn ln_sum(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        if x.is_nan() && y.is_nan() { f64::NAN } else if x.is_nan() { y } else { x }
    } else if x > y {
        x + eln(1.0 + eexp(y - x))
    } else {
        y + eln(1.0 + eexp(x - y))
    }
}

#[inline]
pub fn ln_prod(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() { f64::NAN } else { x + y }
}

#[allow(dead_code)]
#[inline]
pub fn ln_greater_than(x: f64, y: f64) -> bool {
    if x.is_nan() || y.is_nan() { !x.is_nan() } else { x > y }
}

#[allow(dead_code)]
pub fn uniform_pdf(lb: f64, ub: f64, x: f64) -> f64 {
    if x >= lb && x <= ub { 1.0 / (ub - lb) } else { 0.0 }
}

#[allow(dead_code)]
pub fn normal_pdf(mu: f64, sigma: f64, x: f64) -> f64 {
    let d = x - mu;
    (1.0 / (2.0 * (sigma * sigma) * std::f64::consts::PI).sqrt()) * (-(d * d) / (2.0 * (sigma * sigma))).exp()
}

#[allow(dead_code)]
pub fn cauchy_pdf(loc: f64, scale: f64, x: f64) -> f64 {
    let z = (x - loc) / scale;
    1.0 / ((scale * std::f64::consts::PI) * (1.0 + z * z))
}
