use std::process::Command;

#[test]
fn runner_advertises_and_executes_wide_arithmetic() {
    let dir = tempfile::tempdir().unwrap();
    let guest = dir.path().join("wide.wat");
    std::fs::write(
        &guest,
        r#"(module
            (import "majit_host" "jit_has_wide_arithmetic" (func $has (result i32)))
            (memory (export "memory") 1)
            (table (export "__indirect_function_table") 1 funcref)
            (func (export "_start")
                call $has i32.const 1 i32.ne if unreachable end
                ;; (2^64 - 1) * 2 has high word 1 and low word 2^64 - 2.
                i64.const -1 i64.const 2 i64.mul_wide_u
                i64.const 1 i64.ne if unreachable end
                i64.const -2 i64.ne if unreachable end))"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_aheui-wasm-runner"))
        .env("AHEUI_WASM_NO_MODULE_CACHE", "1")
        .arg(guest)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
