fn main() {
    let a = [1u8, 2];
    let v = vec![([a.as_ptr(), a.as_ptr()], 0u8)];
    let r = (v[0].0, 0u8);
    let x = unsafe { *r.0[1].wrapping_add(2) };
    assert!(x == x);
}
