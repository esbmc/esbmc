enum Void {}

fn main() {
    let x = esbmc::any_u8();
    let p = &raw const x;
    let r: &u8 = unsafe { *(&raw const p as *const &u8) };
    assert!(*r == x);
    let none: Option<&Void> = None;
    let o = unsafe { (&raw const none).read() };
    assert!(o.is_none());
    let e: &[Void] = &[];
    let s = unsafe { (&raw const e).read() };
    assert!(s.is_empty());
}
