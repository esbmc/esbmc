#![feature(core_intrinsics)]

fn main() {
    let _ = std::intrinsics::size_of::<u8>();
}
