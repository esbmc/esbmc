use std::alloc::{alloc, Layout};

fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let b = unsafe {
        let p = alloc(Layout::array::<u32>(2).unwrap()) as *mut u32;
        p.write(x);
        p.add(1).write(y);
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, 2))
    };
    assert!(b.len() == 2 && b[0] == x && b[1] == y);
}
