fn main() {
    let v = vec![1u8, 2];
    let p = &raw const v as *mut Vec<u8>;
    unsafe { (*p).set_len(1) };
    assert!(v.len() == 1);
}
