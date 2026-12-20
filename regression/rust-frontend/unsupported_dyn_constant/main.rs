trait Tr {
    fn f(&self) -> u8;
}

struct S;

impl Tr for S {
    fn f(&self) -> u8 {
        1
    }
}

const K: &dyn Tr = &S;

fn main() {
    assert!(K.f() == 1);
}
