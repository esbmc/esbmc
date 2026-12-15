// A zero-sized argument is passed through too.
use std::hint::black_box;

fn main() {
    let void = ();
    let nothing = black_box(void);
    assert!(void == nothing);
}
