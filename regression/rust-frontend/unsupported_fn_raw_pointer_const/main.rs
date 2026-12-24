fn a() {}

const POINTER: *const () = a as *const ();

fn main() {
    assert!(POINTER as usize != 0);
}
