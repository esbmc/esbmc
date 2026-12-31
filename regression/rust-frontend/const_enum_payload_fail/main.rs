#[derive(Clone, Copy)]
enum Limit {
    None,
    Max { value: u8, strict: bool },
}

const LIMIT: Limit = Limit::Max { value: 250, strict: true };

fn main() {
    let x = esbmc::any_u8();
    match LIMIT {
        Limit::Max { value, strict } => {
            let headroom = if strict { value + x } else { value };
            assert!(headroom >= 250);
        }
        Limit::None => {}
    }
}
