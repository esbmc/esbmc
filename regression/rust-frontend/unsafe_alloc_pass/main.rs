use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let layout = Layout::array::<u16>(4).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u16;
        let v = esbmc::any_u16();
        *p = v;
        *p.add(1) = 12;
        *p.add(2) = 8928;
        *p.add(3) = 499;
        let q = realloc(p as *mut u8, layout, 16) as *mut u16;
        assert!(*q == v);
        assert!(*q.add(1) == 12);
        assert!(*q.add(3) == 499);
        *q.add(7) = 1;
        assert!(*q.add(7) == 1);
        dealloc(q as *mut u8, Layout::array::<u16>(8).unwrap());

        let z = alloc_zeroed(Layout::new::<u32>()) as *mut u32;
        assert!(*z == 0);
        *z = 7;
        assert!(*z == 7);
        dealloc(z as *mut u8, Layout::new::<u32>());
    }
}
