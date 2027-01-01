#[derive(Clone, Copy)]
struct S {
    a: u32,
    b: u8,
}
static mut X: S = S { a: 1, b: 2 };
fn main() {
    let p = &raw mut X as *mut u8;
    let i = esbmc::any_usize();
    esbmc::assume(i < 5);
    unsafe {
        let v = *p.add(i);
        assert!(i != 4 || v == 2);
        *p.add(6) = 9;
        assert!(*p.add(6) == 9);
    }
}
