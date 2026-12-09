//! Aheui runtime bindings for the shared codewriter artifacts.

use std::sync::{Arc, OnceLock};

use majit_jitcode::artifacts::JitCodeIndex;
use majit_jitcode::jitcode::{BhDescr, JitCode};
use majit_metainterp::EmbeddedJitCodeTable;
use majit_metainterp::JitCode as RuntimeJitCode;

const JITCODES_INDEX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes_index.bin"));
const JITCODES_BODIES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes.bin"));
const DESCRS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/descrs.bin"));
const LIVENESS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/liveness.bin"));
const SYMBOLIC_FNADDR_PATHS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/symbolic_fnaddr_paths.bin"));

fn jitcode_index() -> &'static JitCodeIndex {
    static INDEX: OnceLock<JitCodeIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        JitCodeIndex::decode(JITCODES_INDEX, JITCODES_BODIES).expect("aheui JitCode index")
    })
}

fn load_pipeline_jitcodes() -> Vec<Arc<JitCode>> {
    let index = jitcode_index();
    (0..index.names.len())
        .map(|i| index.load(JITCODES_BODIES, i).expect("aheui JitCode"))
        .collect()
}

fn load_pipeline_descrs() -> Vec<BhDescr> {
    bincode::deserialize(DESCRS).expect("aheui descriptors")
}

fn symbolic_fnaddr_paths() -> &'static [(i64, String)] {
    static PATHS: OnceLock<Vec<(i64, String)>> = OnceLock::new();
    PATHS.get_or_init(|| {
        bincode::deserialize(SYMBOLIC_FNADDR_PATHS).expect("aheui symbolic fnaddrs")
    })
}

#[cfg(test)]
fn load_symbolic_fnaddr_paths() -> Vec<(i64, String)> {
    symbolic_fnaddr_paths().to_vec()
}

fn pipeline_liveness() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| bincode::deserialize(LIVENESS).expect("aheui liveness"))
}

pub fn prebuild_pipeline_liveness(assembler: &mut majit_metainterp::Assembler) {
    assembler.prepend_embedded_liveness(pipeline_liveness());
}

// `aheui_runtime::band`'s six escapes. The band helpers reach `val_*` only
// through these, so binding them is what keeps the pipeline from having to lower
// the value layer's closures and generics — see the escape block in `band.rs`.
macro_rules! band_escape {
    ($shim:ident, $val_op:ident) => {
        extern "C" fn $shim(r2: i64, r1: i64) -> i64 {
            use aheui_runtime::value::{val_as_raw_i64, val_from_raw_i64, $val_op};
            val_as_raw_i64($val_op(val_from_raw_i64(r2), val_from_raw_i64(r1)))
        }
    };
}

band_escape!(band_promote_add, val_add);
band_escape!(band_promote_sub, val_sub);
band_escape!(band_promote_mul, val_mul);
band_escape!(band_promote_div, val_div);
band_escape!(band_promote_mod, val_mod);

extern "C" fn band_compare_ge(r2: i64, r1: i64) -> i64 {
    use aheui_runtime::value::{val_as_raw_i64, val_from_i32, val_from_raw_i64, val_ge};
    let ge = val_ge(&val_from_raw_i64(r2), &val_from_raw_i64(r1));
    val_as_raw_i64(val_from_i32(ge as i32))
}

// blackhole.py bhimpl_inline_call_* invokes a helper's native fnaddr, even
// when tracing normally descends into its JitCode. Keep these ABI shims on the
// same value implementation used by the interpreter.
extern "C" fn floor_div_i64(a: i64, b: i64) -> i64 {
    aheui_runtime::value::floor_div_i64(a, b)
}

extern "C" fn floor_mod_i64(a: i64, b: i64) -> i64 {
    aheui_runtime::value::floor_mod_i64(a, b)
}

fn runtime_fnaddr_bindings() -> [(&'static str, i64); 8] {
    // `CallPath.canonical_key` strips the local-crate root (`strip_alias_crate_prefix`,
    // `bookkeeper.py Bookkeeper.getdesc`): the artefact records `value::floor_div_i64`,
    // not `aheui_runtime::value::floor_div_i64`. `materialize_with_symbolic_fnaddrs`
    // matches the recorded path exactly.
    [
        (
            "value::floor_div_i64",
            floor_div_i64 as *const () as usize as i64,
        ),
        (
            "value::floor_mod_i64",
            floor_mod_i64 as *const () as usize as i64,
        ),
        (
            "band::promote_add",
            band_promote_add as *const () as usize as i64,
        ),
        (
            "band::promote_sub",
            band_promote_sub as *const () as usize as i64,
        ),
        (
            "band::promote_mul",
            band_promote_mul as *const () as usize as i64,
        ),
        (
            "band::promote_div",
            band_promote_div as *const () as usize as i64,
        ),
        (
            "band::promote_mod",
            band_promote_mod as *const () as usize as i64,
        ),
        (
            "band::compare_ge",
            band_compare_ge as *const () as usize as i64,
        ),
    ]
}

/// The materialized table, built once.
///
/// Materializing per lookup would hand out a different `Arc` each call for the
/// same jitcode, which the identity the table exists to keep
/// (`codewriter.py all_jitcodes[jitcode.index] is jitcode`) does not
/// survive: two callers naming one callee would inline-call into two objects.
/// It also re-decodes both blobs every time.
///
/// Installing the pool globally is part of the same one-time step — the shells
/// carry no pool of their own, so until it is installed their `d`/`j` operands
/// resolve to nothing.
fn pipeline_table() -> &'static EmbeddedJitCodeTable {
    static TABLE: OnceLock<&'static EmbeddedJitCodeTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let bindings = runtime_fnaddr_bindings();
        let table = EmbeddedJitCodeTable::materialize_with_symbolic_fnaddrs(
            &load_pipeline_jitcodes(),
            load_pipeline_descrs(),
            symbolic_fnaddr_paths(),
            &bindings,
        );
        table.install_as_global_pool();
        table
    })
}

/// Look up a build-time jitcode by name.
///
/// This is what `__majit_pipeline_jitcode` answers: the `inline_pipeline_*`
/// call policies name their callee by the call's last path segment, which is
/// the only handle that side has. Everything internal to the table addresses
/// its callees by index instead.
pub fn pipeline_jitcode_by_name(name: &str) -> Option<Arc<RuntimeJitCode>> {
    assert!(
        super::helper_spec::HELPERS
            .iter()
            .any(|path| path.last() == Some(&name)),
        "undeclared pipeline helper: {name}"
    );
    pipeline_table().by_name(name).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every path `band.rs` leaves its fast paths through must be bound here.
    ///
    /// An unbound path keeps the `symbolic_fnaddr_for_path` placeholder, and the
    /// first trace that reaches the slow path calls it — the metainterp aborts
    /// naming the hash, but only once a program happens to overflow or divide.
    /// Checking the table directly names the path instead.
    #[test]
    fn band_escape_paths_are_bound() {
        let bound: Vec<&str> = runtime_fnaddr_bindings().iter().map(|(p, _)| *p).collect();
        let symbolic = load_symbolic_fnaddr_paths();
        for path in &bound {
            assert!(
                symbolic.iter().any(|(_, emitted)| emitted == path),
                "unused runtime binding: {path}"
            );
        }
        for escape in [
            "band::promote_add",
            "band::promote_sub",
            "band::promote_mul",
            "band::promote_div",
            "band::promote_mod",
            "band::compare_ge",
        ] {
            assert!(
                symbolic.iter().any(|(_, path)| path == escape),
                "`{escape}` is not a symbolic path the pipeline emitted; \
                 either it was renamed or the pipeline now lowers it inline",
            );
            assert!(bound.contains(&escape), "`{escape}` has no runtime binding");
        }
    }

    /// Every helper the mainloop names with `inline_pipeline_int` must end in a
    /// typed return opcode.
    ///
    /// `lower_value.rs` reads the callee's trailing return to learn which
    /// register carries the result, and a helper whose last block is a join
    /// instead of a return fails there — at aheui startup, as a panic, with no
    /// mention of which helper is at fault. Checking it here names the helper.
    #[test]
    fn band_helpers_end_in_a_typed_return() {
        use majit_metainterp::jitcode::JitCodeRuntimeExt as _;
        for name in [
            "pop_base_known_nonempty",
            "band_add",
            "band_sub",
            "band_mul",
            "band_div",
            "band_mod",
            "band_cmp",
            "band_add_raw",
            "band_sub_raw",
            "band_mul_raw",
            "band_div_raw",
            "band_mod_raw",
            "band_cmp_raw",
        ] {
            let jitcode = pipeline_jitcode_by_name(name)
                .unwrap_or_else(|| panic!("pipeline jitcode `{name}` is missing"));
            assert!(
                jitcode.trailing_return_info().is_some(),
                "`{name}` does not end in a typed return opcode; \
                 its last bytes are {:?}",
                &jitcode.code[jitcode.code.len().saturating_sub(8)..],
            );
        }
    }

    #[test]
    fn signed_wrapping_arithmetic_uses_typed_codewriter_support() {
        // MIR lowers signed wrapping division/remainder to int_floordiv/mod.
        // The opaque <Impl> path also denotes unsigned methods, so binding it
        // globally to a signed function would hide a frontend type mismatch.
        for (_, path) in load_symbolic_fnaddr_paths() {
            assert!(
                !matches!(
                    path.as_str(),
                    "core::num::<Impl>::wrapping_div" | "core::num::<Impl>::wrapping_rem"
                ),
                "untyped wrapping arithmetic escaped translation: {path}"
            );
        }
    }

    #[test]
    fn deserializes_helpers_without_an_unused_portal() {
        let jitcodes = load_pipeline_jitcodes();
        assert!(
            !jitcodes.is_empty(),
            "pipeline must produce the declared helper jitcodes",
        );
        assert!(
            !jitcodes.iter().any(|jc| jc.name == "mainloop"),
            "the macro owns the portal, not the helper pipeline; got {:?}",
            jitcodes
                .iter()
                .map(|jc| jc.name.as_str())
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn descr_pool_resolves_jitcode_entries_to_loaded_callees() {
        let table = pipeline_table();
        assert_eq!(
            table.descrs().len(),
            load_pipeline_descrs().len(),
            "pool entry count must match pipeline.descrs",
        );
        let jitcode_slots = table
            .descrs()
            .iter()
            .filter_map(majit_metainterp::RuntimeBhDescr::as_jitcode)
            .count();
        assert!(
            jitcode_slots > 0,
            "the shared descr pool must carry the inter-jitcode BC_INLINE_CALL links",
        );
        for slot in table.descrs() {
            if let Some(callee) = slot.as_jitcode() {
                assert!(
                    !callee.name().is_empty(),
                    "resolved sub-jitcode must carry a name",
                );
            }
        }
    }

    /// A `j` slot and the name lookup must reach the same object, not two
    /// shells of one body — inline callers must reach the same JitCode as
    /// the table's lookup.
    #[test]
    fn a_named_lookup_and_a_pool_slot_reach_one_object() {
        let table = pipeline_table();
        let by_name = table
            .by_name("swap_nodes_known_two")
            .expect("the pipeline emits `swap_nodes_known_two`");
        let from_pool = table
            .descrs()
            .iter()
            .filter_map(majit_metainterp::RuntimeBhDescr::as_jitcode)
            .find(|callee| callee.name() == "swap_nodes_known_two")
            .expect("`swap_nodes_known_two` is inline-called, so a `j` slot names it");
        assert!(
            Arc::ptr_eq(by_name, from_pool),
            "name lookup and inline-call pool must share one JitCode object",
        );
    }

    /// The chain the dispatch traces into is deeper than one hop, so a callee
    /// reached through the pool must resolve its own operands.
    #[test]
    fn a_callee_reached_through_the_pool_resolves_its_own_inline_calls() {
        let table = pipeline_table();
        let swap_base = pipeline_jitcode_by_name("swap_base_known_two")
            .expect("the pipeline emits `swap_base_known_two`");
        let swap_nodes = table
            .by_name("swap_nodes_known_two")
            .expect("the pipeline emits `swap_nodes_known_two` under `swap_base_known_two`");
        for (index, _) in table.descrs().iter().enumerate() {
            // Both must answer the same pool, at every index — that is what
            // resolving through the global fallback rather than a per-shell
            // copy buys, and it is what a second hop needs.
            assert!(
                std::ptr::eq(
                    swap_base
                        .descr_at(index)
                        .expect("global pool covers every index"),
                    swap_nodes
                        .descr_at(index)
                        .expect("global pool covers every index"),
                ),
                "descr {index} must resolve to one entry for every jitcode; a \
                 per-shell pool makes the depth a lookup happened at decide \
                 whether it resolves at all",
            );
        }
    }
}
