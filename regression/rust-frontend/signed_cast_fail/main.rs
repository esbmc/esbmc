fn main() {
    let x = esbmc::any_i8();
    assert!(x as u8 as i16 == x as i16);
}
