use std::alloc::System;

#[global_allocator]
static GLOBAL: System = System;

fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![x];
    v.push(1);
    let b = Box::new(v[0]);
    assert!(*b == x && v[1] == 1);
}
