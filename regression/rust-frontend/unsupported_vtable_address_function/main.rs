// `cast` is called by core's `map`.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

fn main() {
    let x = 5u32;
    let r: &dyn T = &x;
    assert!(r.get() == 5);
    let words = Some(&raw const r).map(<*const &dyn T>::cast::<usize>);
    let vtable = unsafe { *words.unwrap().add(1) };
    assert!(vtable < 1000);
}
