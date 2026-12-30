use std::mem::MaybeUninit;
fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let src = [1.5f32, 2.0, 3.0];
    let mut buf = [const { MaybeUninit::<f32>::uninit() }; 3];
    let s = buf[..n].write_copy_of_slice(&src[..n]);
    assert!(s.len() == n && (n < 3 || s[2] == 3.0));
}
