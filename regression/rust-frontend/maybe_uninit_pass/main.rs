use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();

    let mut u = MaybeUninit::<u8>::uninit();
    u.write(x);
    unsafe {
        assert!(*u.as_ptr() == x);
    }

    let mut n = MaybeUninit::new(y);
    unsafe {
        assert!(*n.as_ptr() == y);
        *n.as_mut_ptr() = x;
        assert!(*n.as_ptr() == x);
    }

    let mut a = MaybeUninit::<[u8; 2]>::uninit();
    a.write([x, y]);
    unsafe {
        assert!((*a.as_ptr())[0] == x);
        assert!((*a.as_ptr())[1] == y);
    }
}
