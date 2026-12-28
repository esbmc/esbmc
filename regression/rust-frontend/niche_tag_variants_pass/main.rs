#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Token {
    Letter(char),
    Space,
    End,
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x <= 0x110001);
    let p = &raw const x as *const Token;
    let letter = unsafe { matches!(*p, Token::Letter(_)) };
    assert!(letter == (x != 0x110000 && x != 0x110001));
}
