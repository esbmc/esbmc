enum Light {
    Red,
    Green,
}

fn main() {
    let light = if esbmc::any_bool() { Light::Red } else { Light::Green };
    assert!(matches!(light, Light::Red | Light::Green));
}
