use std::mem::{transmute, MaybeUninit};

#[derive(Clone, Copy)]
struct Pair {
    a: u8,
    b: u16,
}

fn main() {
    let x = esbmc::any_u16();
    let y = esbmc::any_u16();
    let wrapped: [MaybeUninit<u16>; 3] = unsafe { transmute([x, y, 5]) };
    unsafe {
        assert!(*wrapped[0].as_ptr() == x);
        assert!(*wrapped[1].as_ptr() == y.wrapping_add(1));
        assert!(*wrapped[2].as_ptr() == 5);
    }

    let pairs: [MaybeUninit<Pair>; 2] =
        unsafe { transmute([Pair { a: x as u8, b: y }, Pair { a: y as u8, b: 7 }]) };
    unsafe {
        assert!((*pairs[0].as_ptr()).a == x as u8);
        assert!((*pairs[0].as_ptr()).b == y);
        assert!((*pairs[1].as_ptr()).a == y as u8);
        assert!((*pairs[1].as_ptr()).b == 7);
    }
}
