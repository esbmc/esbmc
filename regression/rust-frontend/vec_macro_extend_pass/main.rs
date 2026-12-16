fn main() {
    let w = vec![0xFFFF_FFFFu32; 2];
    assert!(w.len() == 2);
    assert!(w[0] == 0xFFFF_FFFF && w[1] == 0xFFFF_FFFF);
}
