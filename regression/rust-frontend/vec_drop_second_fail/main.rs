// The destructor of the second element fails, for one input only.
struct Checked(u8);

impl Drop for Checked {
    fn drop(&mut self) {
        assert!(self.0 != 9);
    }
}

fn main() {
    let a = esbmc::any_u8();
    let v = vec![Checked(0), Checked(a)];
    assert!(v.len() == 2);
}
