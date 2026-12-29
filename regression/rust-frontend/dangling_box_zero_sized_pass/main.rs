use std::mem::forget;

struct Empty;

fn main() {
    let address = 8usize;
    let p = &raw const address;
    // A box of a zero-sized value has no allocation.
    forget(unsafe { p.cast::<Box<()>>().read() });
    forget(unsafe { p.cast::<Box<Empty>>().read() });
    forget(unsafe { p.cast::<Box<[u64; 0]>>().read() });
}
