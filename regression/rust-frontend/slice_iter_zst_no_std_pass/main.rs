#![no_std]
extern crate std;

// The iterator holds its length in a pointer, which is not a function's address.
fn f() {}

fn main() {
    let address = f as fn() as usize;
    assert!(address != 0);
    let mut n = 0;
    for _ in [(); 3].iter() {
        n += 1;
    }
    assert!(n == 3);
}
