// An alignment that only the solver knows aligns the object.
use std::alloc::{alloc, dealloc, realloc, Layout};
fn main() {
    let align = esbmc::any_usize();
    esbmc::assume(align == 4 || align == 8 || align == 32);
    let layout = Layout::from_size_align(4, align).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u32;
        p.write(5);
        assert!(*p == 5 && (align != 32 || p as usize % 32 == 0));
        let p = realloc(p as *mut u8, layout, 8) as *mut u32;
        p.add(1).write(6);
        assert!(*p.add(1) == 6 && (align != 32 || p as usize % 32 == 0));
        dealloc(p as *mut u8, Layout::from_size_align(8, align).unwrap());
    }
}
