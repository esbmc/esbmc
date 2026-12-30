use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    let src = [Box::new(x), Box::new(4)];
    let mut buf = [const { MaybeUninit::<Box<u32>>::uninit() }; 2];
    let s = buf.write_clone_of_slice(&src);
    *s[0] ^= 1;
    assert!(*s[0] == x ^ 1 && *s[1] == 4);
    assert!(*src[0] == x);
    unsafe { buf.assume_init_drop() };
}
