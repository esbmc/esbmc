// A constant table of closures and functions as `dyn Fn`.
fn same(x: u8) -> u8 {
    x
}

const STEPS: [&dyn Fn(u8) -> u8; 3] = [&|x| x / 2, &same, &|x| !x];

fn main() {
    let (i, x) = (esbmc::any_u8() % 3, esbmc::any_u8());
    let y = STEPS[i as usize](x);
    assert!(i == 2 || y <= x);
    assert!(i != 2 || y == 255 - x);
}
