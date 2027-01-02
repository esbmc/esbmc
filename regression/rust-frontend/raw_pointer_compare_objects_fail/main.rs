// Natively the end of A may be the start of B; ESBMC's layout never places
// them so, and fails the comparison rather than report it false.
static A: [u8; 4] = [1, 2, 3, 4];
static B: [u8; 4] = [5, 6, 7, 8];

fn main() {
    assert!(A.as_ptr_range().end != B.as_ptr());
}
