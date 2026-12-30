use std::mem::MaybeUninit;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n == 2 || n == 3);
    let mut buf = [const { MaybeUninit::<u8>::uninit() }; 3];
    buf.write_clone_of_slice(&[1, 2, 3][..n]);
}
