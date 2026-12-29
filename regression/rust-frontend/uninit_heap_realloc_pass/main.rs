use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let layout = Layout::array::<u8>(2).unwrap();
    let grown = Layout::array::<u8>(4).unwrap();
    unsafe {
        let p = alloc(layout);
        p.write(1);
        p.add(1).write(2);
        let p = realloc(p, layout, 4);
        p.add(2).write(3);
        assert!(p.read() == 1 && p.add(1).read() == 2 && p.add(2).read() == 3);
        dealloc(p, grown);
        let q = alloc_zeroed(grown);
        assert!(q.add(3).read() == 0);
        dealloc(q, grown);
    }
}
