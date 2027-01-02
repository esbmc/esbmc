use std::cell::Cell;

thread_local!(static COUNT: Cell<u8> = const { Cell::new(0) });

fn bump() {
    COUNT.set(COUNT.get() + 1);
}
fn skip() {}

struct Hooks {
    hooks: Vec<Box<dyn Fn()>>,
}

fn main() {
    let twice = esbmc::any_bool();
    let second: fn() = if twice { bump } else { skip };
    let hooks = Hooks {
        hooks: vec![Box::new(bump as fn()), Box::new(second)],
    };
    for hook in &hooks.hooks {
        hook();
    }
    assert!(COUNT.get() == 1 + twice as u8);
}
