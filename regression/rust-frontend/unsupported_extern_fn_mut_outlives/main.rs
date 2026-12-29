extern "C" {
    fn keep<'a>(x: &'a mut u32)
    where
        'a: 'static;
}

fn main() {
    let x = Box::leak(Box::new(1));
    unsafe { keep(x) };
}
