#[derive(Clone, Copy)]
enum Code {
    A = 5,
    B = 2,
    C = -1,
}

const PICK: Code = Code::B;
const LAST: Code = Code::C;

fn main() {
    let b = esbmc::any_bool();
    let c = if b { PICK } else { LAST };
    let v = c as i8;
    assert!(v == 2 || v == -1);
    assert!(matches!(c, Code::A | Code::C));
}
