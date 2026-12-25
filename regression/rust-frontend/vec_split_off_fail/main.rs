fn main() {
    let mut v = vec![1u8, 2, esbmc::any_u8()];
    let tail = v.split_off(1);
    assert!(tail[1] != 77);
}
