use std::sync::Arc;

#[inline(never)]
fn leak() {
    let a = Arc::new(esbmc::any_u8());
    unsafe { Arc::increment_strong_count(Arc::as_ptr(&a)) };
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
