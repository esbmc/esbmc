#[derive(Clone, Copy)]
enum State {
    Idle,
    Run(u8),
}

fn main() {
    let mut s = State::Idle;
    let mut i = 0u8;
    while i < 10 {
        s = match s {
            State::Idle => State::Run(0),
            State::Run(n) => State::Run(if n < 5 { n + 1 } else { 0 }),
        };
        i += 1;
    }
    if let State::Run(n) = s {
        assert!(n <= 5);
    }
}
