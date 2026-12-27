struct Holder<F> { id: u8, run: F }
fn main() {
    let x = [5u32, 6];
    let h = Holder { id: 1, run: move |i: usize| {
        let p = &x[i] as *const u32 as *mut u32;
        unsafe { p.write(1) };
        x[i]
    } };
    assert!((h.run)(1) == 1 && h.id == 1);
}
