fn five() -> u32 {
    5
}

fn twice(x: u32) -> u32 {
    x * 2
}

fn apply(f: &dyn Fn(u32) -> u32, x: u32) -> u32 {
    f(x)
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 1000);
    let k = 3u32;
    let add = |v: u32| v + k;
    let dbl = |v: u32| v * 2;
    let f: &dyn Fn(u32) -> u32 = if x > 10 { &add } else { &dbl };
    assert!(apply(f, x) == if x > 10 { x + 3 } else { 2 * x });
    let digits: &dyn Fn(u32, u32) -> u32 = &|a, b| a * 10 + b;
    assert!(digits(x % 10, 3) == x % 10 * 10 + 3);
    let g: &dyn Fn() -> u32 = &five;
    assert!(g() == 5);
    assert!(apply(&twice, x) == 2 * x);
    let b: Box<dyn Fn(u32) -> u32> = Box::new(move |v| v + k + 1);
    assert!(b(x) == x + 4);
    let item: Box<dyn Fn(u32) -> u32 + Send> = Box::new(twice);
    assert!(item(x) == 2 * x);
}
