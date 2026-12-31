fn main() {
    let at = esbmc::any_usize();
    esbmc::assume(at <= 2);
    let mut v = vec![1u8, 2];
    let tail = v.split_off(at);
    assert!(v.len() == at && tail.len() == 2 - at);
    assert!(at == 2 || tail[0] as usize == at + 1);
}
