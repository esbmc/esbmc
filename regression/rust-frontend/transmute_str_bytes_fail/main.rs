fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 4);
    let s = "Rust";
    let b = unsafe { std::mem::transmute::<&str, &[u8]>(s) };
    assert!(b.len() == 4);
    assert!(b[n as usize] != 116);
}
