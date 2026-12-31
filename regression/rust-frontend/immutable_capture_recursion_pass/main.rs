fn apply(f: &mut dyn FnMut(u32) -> u32, depth: u32) -> u32 {
    if depth == 0 {
        return f(0);
    }
    let mut total = 0;
    let mut g = move |v: u32| {
        let p = &raw mut total;
        unsafe { *p += depth + v };
        total
    };
    apply(&mut g, depth - 1) + f(depth)
}
fn main() {
    let base = 10u32;
    let mut calls = 0u32;
    let mut f: Box<dyn FnMut(u32) -> u32> = Box::new(move |v| {
        calls += 1;
        base + v + calls
    });
    assert!(apply(&mut *f, 2) == 17);
}
