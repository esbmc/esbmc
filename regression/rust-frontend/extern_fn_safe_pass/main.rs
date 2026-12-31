unsafe extern "C" {
    #[link_name = "level_in_c"]
    safe fn level(x: bool) -> u8;
}

fn main() {
    let x = esbmc::any_bool();
    let l = level(x);
    esbmc::assume(l > x as u8);
    assert!(l != 0);
}
