#[global_allocator]
static GLOBAL: std::alloc::System = std::alloc::System;

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 3);
    let shown = &[1.5, 2.5, 3.5][..usize::from(n)];
    println!("{:?}", shown);
    assert!(shown.len() < 3);
}
