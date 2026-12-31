use std::num::NonZero;
use std::ptr::NonNull;

fn main() {
    let x = 7u8;
    let address = NonZero::new((&raw const x).addr()).unwrap();
    // A pointer without provenance may not read `x`, whatever its address.
    let p = NonNull::<()>::without_provenance(address).cast::<u8>();
    assert!(unsafe { p.read() } == 7);
}
