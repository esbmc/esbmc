// Only one of the two concrete types has a destructor that panics.
trait T {
    fn id(&self) -> u8;
}

struct Quiet(u8);
struct Loud(u8);

impl T for Quiet {
    fn id(&self) -> u8 {
        self.0
    }
}
impl T for Loud {
    fn id(&self) -> u8 {
        self.0
    }
}
impl Drop for Quiet {
    fn drop(&mut self) {
        self.0 = 0;
    }
}
impl Drop for Loud {
    fn drop(&mut self) {
        assert!(self.0 != 7, "loud seven");
    }
}

fn main() {
    let v = esbmc::any_u8();
    let b: Box<dyn T> = if v < 7 {
        Box::new(Quiet(v))
    } else {
        Box::new(Loud(v))
    };
    assert!(b.id() == v);
}
