fn make(x: u32) -> impl FnMut() -> u32 {
    let mut n = 0;
    move || {
        n += 1;
        let p = &raw const x;
        unsafe { *p + n }
    }
}
fn main() {
    let mut f = Box::new(make(1));
    assert!(f() == 2);
    *f = make(10);
    assert!(f() == 11);
    let mut g = make(20);
    std::mem::swap(&mut *f, &mut g);
    assert!(f() == 21);
    assert!(g() == 12);
}
