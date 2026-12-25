fn a() {}

fn main() {
    let address = a as usize;
    let f = unsafe { std::mem::transmute::<usize, fn()>(address) };
    f();
}
