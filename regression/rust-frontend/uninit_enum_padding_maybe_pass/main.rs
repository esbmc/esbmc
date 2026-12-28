use std::mem::MaybeUninit;

#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Shape {
    Pair(u8, u16),
    Bytes(u8, u8, u16),
}

fn main() {
    let mut x = MaybeUninit::<Shape>::uninit();
    let p = x.as_mut_ptr() as *mut u8;
    unsafe {
        *p.add(3) = 7;
        *p = 0;
    }
    let y = x;
    let q = y.as_ptr() as *const u8;
    assert!(unsafe { *q.add(3) } == 7);
    let _ = (Shape::Pair(1, 2), Shape::Bytes(1, 2, 3));
}
