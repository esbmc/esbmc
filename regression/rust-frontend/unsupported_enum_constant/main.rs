#[derive(Clone, Copy)]
enum Light {
    Red,
    Green,
}

const START: Light = Light::Green;

fn main() {
    let light = if esbmc::any_bool() { Light::Red } else { START };
    assert!(matches!(light, Light::Red | Light::Green));
}
