use std::alloc::{alloc, dealloc, Layout};
fn main() {
    let layout = Layout::array::<u8>(3).unwrap();
    unsafe {
        let p = alloc(layout);
        p.write(1);
        p.add(1).write(2);
        // The overlapping halves exchange: byte 2, never written, moves.
        std::ptr::swap(p as *mut [u8; 2], p.add(1) as *mut [u8; 2]);
        let k = esbmc::any_usize();
        esbmc::assume(k == 1 || k == 2);
        let x = p.add(k).read();
        assert!(x == k as u8);
        dealloc(p, layout);
    }
}
