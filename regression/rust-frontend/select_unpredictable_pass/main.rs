use std::hint::select_unpredictable;

fn main() {
    let c = esbmc::any_bool();
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    let r = select_unpredictable(c, a, b);
    if c {
        assert!(r == a);
    } else {
        assert!(r == b);
    }
    let x = 1u8;
    let y = 2u8;
    let p = select_unpredictable(c, &x as *const u8, &y as *const u8);
    assert!(unsafe { *p } == if c { 1 } else { 2 });
    let s = select_unpredictable(c, -5i64, 7i64);
    assert!(s == -5 || s == 7);
    assert!((s == -5) == c);
}
