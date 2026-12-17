#[derive(Clone, Copy)]
enum Mode {
    Off,
    On(bool),
}

const MODE: Option<Mode> = Some(Mode::On(true));

fn main() {
    let b = esbmc::any_bool();
    let m = if b { MODE } else { None };
    assert!(!matches!(m, Some(Mode::On(true))));
}
