trait T<'a> {
    fn get(&self, x: &'a u8) -> u8;
}
impl<'a> T<'a> for u8 {
    fn get(&self, x: &'a u8) -> u8 {
        *x
    }
}

fn main() {
    let s = 0u8;
    let one: &dyn T<'static> = &s;
    assert!(one.get(&4) == 4);
    // Lifetimes aside, both are the same trait.
    let all: &dyn for<'a> T<'a> = &s;
    let r: &dyn T<'static> = unsafe { *(&raw const all as *const &dyn T<'static>) };
    assert!(r.get(&3) == 3);
}
