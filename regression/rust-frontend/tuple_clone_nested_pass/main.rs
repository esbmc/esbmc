fn main() {
    let x = esbmc::any_u8();
    let t = (((((((x, 1u8), 2u8), 3u8), 4u8), 5u8), 6u8), 7u8);
    let c = t.clone();
    assert!(c.1 == 7 && c.0 .1 == 6 && c.0 .0 .0 .0 .0 .0 .0 == x);
}
