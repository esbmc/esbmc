use std::alloc::{alloc, Layout};

fn main() {
    let x = esbmc::any_u32();
    let mut v = unsafe {
        let p = alloc(Layout::array::<u32>(4).unwrap()) as *mut u32;
        p.write(x);
        Vec::from_raw_parts(p, 1, 4)
    };
    v.push(5);
    assert!(v.capacity() == 4 && v.len() == 2);
    assert!(v[0] == x && v[1] == 5);
}
