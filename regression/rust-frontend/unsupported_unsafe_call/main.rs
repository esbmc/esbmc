fn main() {
    let x = esbmc::any_u8();
    let y = unsafe { Some(x).unwrap_unchecked() };
    assert!(y == x);
}
