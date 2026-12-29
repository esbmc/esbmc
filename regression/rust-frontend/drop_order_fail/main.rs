// Locals drop in reverse order of declaration, a struct's fields in order of
// declaration: `second` drops first, and within it field `a` before `b`.
struct A;
struct B;
struct Both {
    _a: A,
    _b: B,
}

impl Drop for A {
    fn drop(&mut self) {
        panic!("dropped A");
    }
}

impl Drop for B {
    fn drop(&mut self) {
        panic!("dropped B");
    }
}

fn main() {
    let _first = B;
    let _second = Both { _a: A, _b: B };
}
