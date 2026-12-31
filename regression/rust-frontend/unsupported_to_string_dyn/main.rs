use std::fmt::Display;

fn main() {
    let n = esbmc::any_u8();
    let x: &dyn Display = &n;
    assert!(x.to_string().len() > 0);
}
