use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let proto_root = env::var_os("LITMUS_PROTO_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../litmus-proto"));

    let server_proto = proto_root.join("litmus/server/v1/server.proto");
    assert!(
        server_proto.is_file(),
        "Could not find server.proto at {} (set LITMUS_PROTO_DIR to override)",
        server_proto.display()
    );

    println!("cargo:rerun-if-env-changed=LITMUS_PROTO_DIR");
    println!("cargo:rerun-if-changed={}", server_proto.display());

    prost_build::Config::new()
        .compile_protos(&[server_proto], &[proto_root])
        .expect("failed to compile litmus/server/v1/server.proto");
}
