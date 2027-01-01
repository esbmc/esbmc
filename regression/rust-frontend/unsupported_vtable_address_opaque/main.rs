// The closure behind the `impl Fn` holds a vtable's address.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

fn getter<'a>(r: &'a dyn T) -> impl Fn() -> u32 + 'a {
    move || r.get()
}

fn main() {
    let x = 5u32;
    let get = getter(&x);
    assert!(get() == 5);
    let words = &raw const get as *const () as *const usize;
    let vtable = unsafe { *words.add(1) };
    assert!(vtable < 1000);
}
