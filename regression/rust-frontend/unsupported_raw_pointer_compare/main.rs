const A: *const u8 = 1 as *const u8;
const B: *const u8 = 2 as *const u8;

fn main() {
    assert!(A != B);
}
