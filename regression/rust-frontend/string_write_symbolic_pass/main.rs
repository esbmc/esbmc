use std::fmt::Write;

// Pinned to Bitwuzla: Z3 gives the same verdict, but takes up to a minute.
fn main() {
    let n = esbmc::any_u8();
    let mut s = String::with_capacity(8);
    write!(s, "{n:x}").unwrap();
    assert!(s.len() == if n < 16 { 1 } else { 2 });
}
