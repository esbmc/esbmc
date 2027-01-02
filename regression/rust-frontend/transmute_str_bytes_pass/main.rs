fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 3);
    let s = "Rust";
    let b = unsafe { std::mem::transmute::<&str, &[u8]>(s) };
    assert!(b.len() == 4);
    assert!(b[0] == 82 && b[1] == 117 && b[2] == 115 && b[3] == 116);
    assert!(b[n as usize] != 0);
    assert_eq!(b, &[82, 117, 115, 116]);
}
