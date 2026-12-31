// A boxed closure boxed again as `dyn FnOnce` is called through alloc's
// `FnOnce` impl for `Box`; a failure in the closure reports its own line.
struct Loud(u8);

impl Drop for Loud {
    fn drop(&mut self) {
        assert!(self.0 != 3, "loud three");
    }
}

fn main() {
    let l = Loud(esbmc::any_u8());
    let inner: Box<_> = Box::new(move || drop(l));
    let f: Box<dyn FnOnce()> = Box::new(inner);
    f();
}
