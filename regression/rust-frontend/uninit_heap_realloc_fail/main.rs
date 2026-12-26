use std::alloc::{alloc, dealloc, realloc, Layout};

fn main() {
    let layout = Layout::array::<u8>(2).unwrap();
    unsafe {
        let p = alloc(layout);
        p.write(1);
        // Byte 1 is still uninitialised, and byte 2 is new.
        let p = realloc(p, layout, 4);
        let k = esbmc::any_usize();
        esbmc::assume(k == 0 || k == 1);
        let x = p.add(k).read();
        assert!(x == x);
        dealloc(p, Layout::array::<u8>(4).unwrap());
    }
}
