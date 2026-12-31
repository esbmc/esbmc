#[repr(align(64))]
struct Line(u8);

fn main() {
    let x = esbmc::any_u8();
    let b = Some(Line(x)).map(Box::new).unwrap();
    assert!(&raw const *b as usize % 64 == 0);
    assert!(b.0 == x);
}
