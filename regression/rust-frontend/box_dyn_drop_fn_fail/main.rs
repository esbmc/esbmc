// A `dyn FnOnce` that is dropped without being called drops its captures.
struct Loud(u8);

impl Drop for Loud {
    fn drop(&mut self) {
        assert!(self.0 != 9, "capture dropped");
    }
}

fn main() {
    let l = Loud(esbmc::any_u8());
    let _f: Box<dyn FnOnce() -> Loud> = Box::new(move || l);
}
