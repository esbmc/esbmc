fn pass(x: Option<core::fmt::Arguments<'static>>) -> Option<core::fmt::Arguments<'static>> {
    x
}

fn main() {
    let x: Option<core::fmt::Arguments<'static>> = None;
    let y = pass(x);
    let _ = y;
}
