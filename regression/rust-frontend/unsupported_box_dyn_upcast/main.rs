trait Base {
    fn b(&self) -> u8;
}

trait Sub: Base {}

struct S;

impl Base for S {
    fn b(&self) -> u8 {
        1
    }
}

impl Sub for S {}

fn main() {
    let s: Box<dyn Sub> = Box::new(S);
    let base: Box<dyn Base> = s;
    assert!(base.b() == 1);
}
