use std::alloc::{alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let layout = Layout::array::<u8>(2).unwrap();
    unsafe {
        let p = alloc_zeroed(layout);
        let p = realloc(p, layout, 4);
        let x = p.add(2).read();
        assert!(x == x);
        dealloc(p, Layout::array::<u8>(4).unwrap());
    }
}
