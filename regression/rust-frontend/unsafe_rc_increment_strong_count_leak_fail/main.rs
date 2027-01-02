use std::rc::Rc;

#[inline(never)]
fn leak() {
    let a = Rc::new(esbmc::any_u8());
    unsafe { Rc::increment_strong_count(Rc::as_ptr(&a)) };
}

#[inline(never)]
fn clobber() -> u8 {
    let z = [0u8; 4096];
    std::hint::black_box(z)[7]
}

fn main() {
    leak();
    clobber();
}
