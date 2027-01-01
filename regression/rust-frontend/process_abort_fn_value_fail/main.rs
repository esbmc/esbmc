fn check(ok: bool, otherwise: fn() -> !) {
    if !ok {
        otherwise();
    }
}

fn main() {
    check(esbmc::any_u8() < 200, std::process::abort);
}
