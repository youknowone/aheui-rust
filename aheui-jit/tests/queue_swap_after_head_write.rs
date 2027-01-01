//! `OP_SWAP` must read the `head` its own trace just wrote, on a queue.
//!
//! `Stack`, `Queue` and `Port` deliberately pun a `{ head, size }` prefix, and
//! a field descriptor carries the nominal struct its base was declared as. The
//! swap arm reaches `head` through the selected-storage reference, which is
//! declared `Stack`; a queue op spliced into the same trace writes `head` under
//! `Queue`. That is two descriptor identities for one word, and the optimizer's
//! field cache is keyed by identity: a read under one is neither served by, nor
//! forces, a pending store under the other. What that costs is a swap performed
//! at the node `head` pointed at *before* the write — one node too far down the
//! chain, exchanging the wrong pair of values.
//!
//! The loop swaps in three positions that differ in what wrote `head` last:
//! after nothing, after a duplicate, and after the two pops a fold performs.
//! Displacing any one of them by a single node moves the final value, and moves
//! it to a different wrong value in each case, so a mismatch says which
//! position failed rather than only that one did.

mod common;

use ahsembler::compiler::Program;
use ahsembler::consts::{
    OP_ADD, OP_BRPOP1, OP_BRPOP2, OP_DUP, OP_HALT, OP_JMP, OP_POP, OP_PUSH, OP_SEL, OP_SWAP,
    VAL_PORT, VAL_QUEUE,
};
use common::{Asm, ITERATIONS, LABEL_END, LABEL_LOOP, NONE, QOp, SEED, seed_value};

/// `SEL 21; PUSH×SEED; loop { SWAP; DUP; SWAP; ADD; SWAP; ADD }; HALT`.
fn queue_swap_drain() -> Program {
    let mut asm = Asm::new();
    asm.emit(OP_SEL, VAL_QUEUE as i32)
        .emit_n(SEED, OP_PUSH, seed_value)
        .label(LABEL_LOOP)
        // A swap with no preceding head write in this trip.
        .emit_all([(OP_BRPOP2, LABEL_END), (OP_SWAP, NONE)])
        // A swap behind a duplicate, which links a new node ahead of `head`.
        .emit_all([
            (OP_BRPOP1, LABEL_END),
            (OP_DUP, NONE),
            (OP_BRPOP2, LABEL_END),
            (OP_SWAP, NONE),
        ])
        // A swap behind a fold, whose two pops advance `head` twice.
        .emit_all([
            (OP_BRPOP2, LABEL_END),
            (OP_ADD, NONE),
            (OP_BRPOP2, LABEL_END),
            (OP_SWAP, NONE),
            (OP_BRPOP2, LABEL_END),
            (OP_ADD, NONE),
        ])
        .emit(OP_JMP, LABEL_LOOP)
        .label(LABEL_END)
        .emit(OP_HALT, NONE);
    asm.build()
}

#[test]
fn a_queue_swap_reads_the_head_its_own_trace_wrote() {
    // `incminimark.py` `read_from_env('PYPY_GC_NURSERY')` / `debug_tiny_nursery`.
    // Below `minsize` the arena stays large enough for one object and the
    // request becomes the post-reserve budget, so a compiled Port loop
    // collects during `execute_token`. This process has one `#[test]`.
    // SAFETY: MiniMark reads the name once at `MiniMarkGC::new`.
    unsafe { std::env::set_var("PYPY_GC_NURSERY", "4096") };

    let expected = common::drain_queue_model(&[
        QOp::Swap,
        QOp::Dup,
        QOp::Swap,
        QOp::Fold,
        QOp::Swap,
        QOp::Fold,
    ]);

    assert_eq!(
        common::run(&queue_swap_drain()),
        expected,
        "the queue drain disagrees with the storage's own rules. A swap that \
         read `head` from before the duplicate or the pops ahead of it lands on \
         the wrong pair of nodes, and each of the loop's three swap positions \
         fails to a different value"
    );
    common::assert_compiled("the queue swap arm's lowering");

    // Same binary: one `#[test]` (`common/mod.rs`). Port still chains Nodes
    // (`linkedlist.py` `Port`); the hot loop pushes and pops it.
    let program = port_push_pop_drain();
    aheui_jit::init_gc_subsystem();
    let interp = aheui_runtime::value::val_to_i64(&aheuinterpreter::interp::mainloop(&program));
    let jit = common::run(&program);
    assert_eq!(
        jit, interp,
        "compiled Port push/pop disagrees with `--jit=off`"
    );
    assert_eq!(
        jit, PORT_SENTINEL as i64,
        "the sentinel Node did not escape"
    );
    let stats = aheui_jit::last_jit_stats().expect("mainloop records its JitStats");
    assert_eq!(
        stats.internal_compile_panics, 0,
        "compiled Port allocation panicked inside the JIT"
    );
    common::assert_compiled("Port storage Node allocation");

    // `OP_SEL` intern `selected_ref` as a `ConstPtr` while Nodes are
    // allocated. A major that does not stamp intern holders reuses the
    // virtualizable-identity index (`const_ptr_table::sweep_untraced` /
    // `intern_under`). `selected_ref` is a native `ListBase*`
    // (`Storage::new_boxed`); the extra-root still has to keep the
    // identity intern live.
    let program = sel_switch_port_drain();
    aheui_jit::init_gc_subsystem();
    let interp = aheui_runtime::value::val_to_i64(&aheuinterpreter::interp::mainloop(&program));
    let jit = common::run(&program);
    assert_eq!(
        jit, interp,
        "compiled Port drain with OP_SEL disagrees with `--jit=off`"
    );
    assert_eq!(
        jit, PORT_SENTINEL as i64,
        "the sentinel Node did not escape the OP_SEL drain"
    );
    common::assert_compiled("Port OP_SEL intern of selected_ref");

    // Each trip swaps the marker under the filler and pops the filler, so only
    // a loop whose every swap took effect halts with the marker.
    let program = port_swap_drain();
    aheui_jit::init_gc_subsystem();
    let interp = aheui_runtime::value::val_to_i64(&aheuinterpreter::interp::mainloop(&program));
    let jit = common::run(&program);
    assert_eq!(jit, interp, "compiled Port swap disagrees with `--jit=off`");
    assert_eq!(jit, PORT_MARKER as i64, "a Port swap was lost");
    common::assert_compiled("the Port swap arm's lowering");
}

/// Sentinel that stays on the Port across every compiled iteration so a
/// Node escapes the loop body (`linkedlist.py` `Port` still chains Nodes).
const PORT_SENTINEL: i32 = 7;
const PORT_FILLER: i32 = 2;
/// Top of the Port in [`port_swap_drain`], distinct from every other value.
const PORT_MARKER: i32 = 9;

/// `SEL Port; PUSH sentinel; PUSH×N filler; loop { BRPOP2; POP; PUSH 1; POP }`.
/// Each trip nets one filler off; the sentinel Node stays at the bottom.
fn port_push_pop_drain() -> Program {
    let mut asm = Asm::new();
    asm.emit(OP_SEL, VAL_PORT as i32)
        .emit(OP_PUSH, PORT_SENTINEL)
        .emit_n(ITERATIONS, OP_PUSH, |_| PORT_FILLER)
        .label(LABEL_LOOP)
        .emit(OP_BRPOP2, LABEL_END)
        .emit(OP_POP, NONE)
        .emit(OP_PUSH, 1)
        .emit(OP_POP, NONE)
        .emit(OP_JMP, LABEL_LOOP)
        .label(LABEL_END)
        .emit(OP_HALT, NONE);
    asm.build()
}

/// `SEL Port; PUSH sentinel; PUSH×N filler; PUSH marker;
/// loop { BRPOP2; SWAP; POP; DUP; SWAP; POP }`. The second swap follows a
/// residual write of `head`.
fn port_swap_drain() -> Program {
    let mut asm = Asm::new();
    asm.emit(OP_SEL, VAL_PORT as i32)
        .emit(OP_PUSH, PORT_SENTINEL)
        .emit_n(ITERATIONS, OP_PUSH, |_| PORT_FILLER)
        .emit(OP_PUSH, PORT_MARKER)
        .label(LABEL_LOOP)
        .emit(OP_BRPOP2, LABEL_END)
        .emit(OP_SWAP, NONE)
        .emit(OP_POP, NONE)
        .emit(OP_DUP, NONE)
        .emit(OP_SWAP, NONE)
        .emit(OP_POP, NONE)
        .emit(OP_JMP, LABEL_LOOP)
        .label(LABEL_END)
        .emit(OP_HALT, NONE);
    asm.build()
}

/// Same Port drain, with `OP_SEL` off the Port and back each trip so the
/// trace interns a changing native `selected_ref` (`ListBase*` inside
/// `Box<Storage>`) next to the virtualizable identity.
fn sel_switch_port_drain() -> Program {
    let mut asm = Asm::new();
    asm.emit(OP_SEL, VAL_PORT as i32)
        .emit(OP_PUSH, PORT_SENTINEL)
        .emit_n(ITERATIONS, OP_PUSH, |_| PORT_FILLER)
        .label(LABEL_LOOP)
        .emit(OP_BRPOP2, LABEL_END)
        .emit(OP_POP, NONE)
        .emit(OP_SEL, 0)
        .emit(OP_SEL, VAL_PORT as i32)
        .emit(OP_PUSH, 1)
        .emit(OP_POP, NONE)
        .emit(OP_JMP, LABEL_LOOP)
        .label(LABEL_END)
        .emit(OP_HALT, NONE);
    asm.build()
}
