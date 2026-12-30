use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    let mut buf = [const { MaybeUninit::<u32>::uninit() }; 2];
    let s = buf.write_copy_of_slice(&[1, x]);
    assert!(s[1] != 77);
}
