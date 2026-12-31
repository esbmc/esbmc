#![allow(dead_code)]

#[derive(Debug)]
struct Five5(u8);
#[derive(Debug)]
struct NineBytes(());
fn main() {
    // The last piece fills the first 8 bytes.
    assert!(format!("{:?}", Five5(1)).capacity() == 8);
    // The name takes 9 bytes at once, which then double.
    let s = format!("{:?}", NineBytes(()));
    assert!(s.capacity() == 18);
}
