use std::cell::Cell;
thread_local! { static X: Cell<(u32, u8)> = const { Cell::new((1, 2)) }; }
fn main() {
    X.with(|x| {
        let p = x.as_ptr() as *const u8;
        let v = unsafe { *p.add(6) };
        assert!(v == v);
    });
}
