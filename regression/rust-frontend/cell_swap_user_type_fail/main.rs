#![no_std]
extern crate std as rust_std;

// Not core's `Cell`, though its path reads the same.
mod std {
    pub mod cell {
        pub struct Cell<T>(T);
        impl<T> Cell<T> {
            pub fn swap(a: *const T, b: *const T) -> bool {
                a == b
            }
        }
    }
}

fn main() {
    let (x, y) = ([1u8, 2], [3u8, 4]);
    let end = (&raw const x as *const u8).wrapping_add(2);
    let same = std::cell::Cell::<u8>::swap(end, &raw const y as *const u8);
    assert!(!same);
}
