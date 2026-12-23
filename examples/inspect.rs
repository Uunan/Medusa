fn main() {
    for p in std::env::args().skip(1) {
        println!(
            "{}",
            medusa::model_registry::inspect(std::path::Path::new(&p))
        );
    }
}
