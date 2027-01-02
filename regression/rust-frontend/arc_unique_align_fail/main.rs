#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

#[repr(align(64))]
struct Wide(u8);

fn main() {
    let x = esbmc::any_u8();
    let mut u = UniqueArc::new(Wide(0));
    u.0 = x;
    assert!(&*u as *const Wide as usize % 64 == 0);
    assert!(UniqueArc::into_arc(u).0 != x);
}
