// No raw pointer of the crate leads to a vtable's address, so what `*const ()` and
// an integer point to is known not to be one.
trait T {
    fn get(&self) -> u32;
}

impl T for u8 {
    fn get(&self) -> u32 {
        *self as u32
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 255);
    let r: &dyn T = &x;
    assert!(r.get() == x as u32);
    let y = [7u8, x];
    let second = unsafe { *(&raw const y as *const () as *const u8).add(1) };
    assert!(second == x);
    let address = &raw const y as usize + 1;
    assert!(unsafe { *(address as *const u8) } == x + 1);
}
