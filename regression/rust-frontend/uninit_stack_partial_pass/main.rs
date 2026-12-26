use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<[u8; 2]>::uninit();
    unsafe {
        let p = u.as_mut_ptr().cast::<u8>();
        p.write(1);
        p.add(1).write(2);
        let a = *u.as_ptr();
        assert!(a[0] == 1 && a[1] == 2);
    }
}
