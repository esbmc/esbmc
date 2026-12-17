// `!=` is PartialEq's default `ne`, lowered from core's MIR; it calls the
// derived `eq`.
#[derive(PartialEq)]
struct P {
    x: u8,
    y: i8,
}

fn main() {
    let p = P { x: esbmc::any_u8(), y: -1 };
    let q = P { x: 7, y: esbmc::any_i8() };
    assert!(p != q);
}
