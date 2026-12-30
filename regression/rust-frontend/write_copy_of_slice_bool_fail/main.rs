use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_bool();
    let mut buf = [const { MaybeUninit::<bool>::uninit() }; 2];
    let s = buf.write_copy_of_slice(&[true, x]);
    assert!(s[0]);
    assert!(s[1]);
}
