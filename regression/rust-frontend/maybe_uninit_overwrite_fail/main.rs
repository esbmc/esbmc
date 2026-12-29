use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    esbmc::assume(x != y);
    let mut u = MaybeUninit::new(x);
    u.write(y);
    unsafe {
        assert!(*u.as_ptr() == x);
    }
}
