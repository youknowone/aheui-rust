//! Verify `#[jit_struct]` descr registration for aheui's linked-list
//! storage types (Node, ListBase, Stack, Queue, Port).

mod common;

use majit_ir::descr::{Descr, GcCache, LLType};
use majit_ir::value::Type;
use majit_macros::jit_struct;

// Local `#[jit_struct]` mirrors isolate descriptor registration from the
// runtime storage implementation exercised by the tests. `#[jit_struct]` takes
// no attributes, so it cannot be told that a leading field is an inlined base;
// each mirror therefore spells out the FLATTENED field sequence the runtime
// type presents — the base's words first, in declaration order, then whatever
// the embedding type adds. That flattening is the whole subject here: the
// per-object field cache is keyed by slot, so the slot a storage's own field
// lands in is decided by how many words the base put ahead of it.

/// Singly-linked list node.
#[jit_struct]
struct AheuiNode {
    value: i64,
    next: Option<Box<AheuiNode>>,
}

/// The two words every storage carries. Declared once at the front of each
/// mirror below, mirroring the base the runtime types embed at offset 0.
#[jit_struct]
struct AheuiListBase {
    head: Option<Box<AheuiNode>>,
    size: usize,
}

/// Stack: the shared base, then the value buffer pointer and its capacity.
#[jit_struct]
struct AheuiStack {
    head: Option<Box<AheuiNode>>,
    size: usize,
    buf: *mut i64,
    cap: u32,
}

/// Queue: the shared base, then the ring buffer pointer, capacity, and front.
#[jit_struct]
struct AheuiQueue {
    head: Option<Box<AheuiNode>>,
    size: usize,
    buf: *mut i64,
    cap: u32,
    front: u32,
}

/// Port (aheui-specific I/O storage).
#[jit_struct]
struct AheuiPort {
    head: Option<Box<AheuiNode>>,
    size: usize,
    last_push: i64,
}

#[test]
fn aheui_shapes_register_descrs() {
    let mut gc = GcCache::new();
    let node = AheuiNode::__majit_register_descrs(&mut gc);
    let base = AheuiListBase::__majit_register_descrs(&mut gc);
    let stack = AheuiStack::__majit_register_descrs(&mut gc);
    let queue = AheuiQueue::__majit_register_descrs(&mut gc);
    let port = AheuiPort::__majit_register_descrs(&mut gc);

    // Each shape gets a distinct SizeDescr. Sharing a field between a base and
    // the types that embed it does not merge their identities or their sizes —
    // only the descriptors for the words they have in common.
    let all = [&node, &base, &stack, &queue, &port];
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert!(!std::sync::Arc::ptr_eq(a, b));
        }
    }

    assert_eq!(AheuiNode::__MAJIT_FIELD_NAMES, &["value", "next"]);
    assert_eq!(AheuiListBase::__MAJIT_FIELD_NAMES, &["head", "size"]);
    // The base's two words lead every storage, in the base's own order.
    for (name, fields) in [
        ("Stack", AheuiStack::__MAJIT_FIELD_NAMES),
        ("Queue", AheuiQueue::__MAJIT_FIELD_NAMES),
        ("Port", AheuiPort::__MAJIT_FIELD_NAMES),
    ] {
        assert_eq!(
            &fields[..AheuiListBase::__MAJIT_FIELD_NAMES.len()],
            AheuiListBase::__MAJIT_FIELD_NAMES,
            "{name} must present the base's words first, or its own fields take \
             slots the base's already hold for the same object",
        );
    }
    assert_eq!(
        AheuiStack::__MAJIT_FIELD_NAMES,
        &["head", "size", "buf", "cap"]
    );
    assert_eq!(
        AheuiQueue::__MAJIT_FIELD_NAMES,
        &["head", "size", "buf", "cap", "front"]
    );
    assert_eq!(
        AheuiPort::__MAJIT_FIELD_NAMES,
        &["head", "size", "last_push"]
    );
}

/// The runtime types this file mirrors present the same flattened word order.
///
/// `#[jit_struct]` numbers slots from declaration order, so a mirror that
/// drifts from the type it stands for keeps passing while describing a shape
/// nothing has. Tie the two together: the runtime base sits at offset 0 of each
/// storage, and each storage's own word sits after the base's whole extent.
#[test]
fn the_mirrors_stand_for_the_runtime_layout() {
    use aheui_runtime::storage::linkedlist::{ListBase, Port, Queue, Stack};

    assert_eq!(std::mem::offset_of!(Stack, base), 0);
    assert_eq!(std::mem::offset_of!(Queue, base), 0);
    assert_eq!(std::mem::offset_of!(Port, base), 0);
    assert_eq!(std::mem::offset_of!(ListBase, head), 0);

    // Own words are declared after the base, so they begin at or past its
    // end — never inside the region `head` and `size` occupy.
    let base_extent = std::mem::size_of::<ListBase>();
    assert!(std::mem::offset_of!(Port, last_push) >= base_extent);
    assert_eq!(std::mem::offset_of!(Stack, buf), base_extent);
    assert_eq!(std::mem::offset_of!(Queue, buf), base_extent);

    // `Stack` is `ListBase` (16 = head 8 + size u32 4 + pad 4) plus `buf`
    // (*mut Val, 8) plus `cap` (u32, 4) plus tail pad 4 for pointer align.
    assert_eq!(std::mem::size_of::<Stack>(), 32);
    assert_eq!(std::mem::size_of::<Queue>(), 32);
}

#[test]
fn aheui_node_field_types_match() {
    let mut gc = GcCache::new();
    let _ = AheuiNode::__majit_register_descrs(&mut gc);
    let key = LLType::struct_key(AheuiNode::__majit_type_id());
    let fields = gc._cache_field.get(&key).unwrap();

    // `value: i64` → Int (bigint lowered to i64 for the integer trace).
    let value_fd = fields.get("value").unwrap().as_field_descr().unwrap();
    assert_eq!(value_fd.field_type(), Type::Int);

    // `next: Option<Box<Node>>` → Ref (the Node* in RPython).
    let next_fd = fields.get("next").unwrap().as_field_descr().unwrap();
    assert_eq!(next_fd.field_type(), Type::Ref);
}

/// The port's own word takes the slot after the base's, not one of theirs.
///
/// A field descriptor carries an `index_in_parent`, and the optimizer's
/// per-object field cache is keyed by it — two fields of one object that report
/// the same slot are served from the same entry.
#[test]
fn the_ports_own_word_follows_the_bases() {
    let mut gc = GcCache::new();
    let _ = AheuiPort::__majit_register_descrs(&mut gc);
    let key = LLType::struct_key(AheuiPort::__majit_type_id());
    let fields = gc._cache_field.get(&key).unwrap();
    let head = fields.get("head").unwrap();
    let size = fields.get("size").unwrap();
    let last_push = fields.get("last_push").unwrap();
    assert!(!std::sync::Arc::ptr_eq(head, last_push));
    let head_fd = head.as_field_descr().unwrap();
    let size_fd = size.as_field_descr().unwrap();
    let last_fd = last_push.as_field_descr().unwrap();
    assert_ne!(head_fd.offset(), last_fd.offset());
    assert_eq!(head_fd.index_in_parent(), 0);
    assert_eq!(size_fd.index_in_parent(), 1);
    assert_eq!(last_fd.index_in_parent(), 2);
}

/// `gc.py GcLLDescr_framework.init_size_descr`: a Node allocated after a
/// Port loop whose trace inlines `swap_base_known_two` (GETFIELD of
/// `Node.next`) carries the same collector tid as the cached Node SizeDescr.
/// KIND_PORT `OP_POP` residualizes (`jit_storage_pop`); SWAP is the portal
/// arm that inlines the Node-touching pipeline jitcode.
#[test]
fn node_alloc_and_sizedescr_share_one_collector_tid() {
    use aheui_runtime::storage::{NODE_NEXT_OFFSET, NODE_SIZE, alloc_node};
    use aheui_runtime::value::val_from_i32;
    use aheuinterpreter::majit_gc::header::header_of;
    use ahsembler::consts::{
        OP_BRPOP2, OP_HALT, OP_JMP, OP_POP, OP_PUSH, OP_SEL, OP_SWAP, VAL_PORT,
    };
    use majit_ir::descr::gc_cache;

    let mut asm = common::Asm::new();
    asm.emit(OP_SEL, VAL_PORT as i32)
        .emit(OP_PUSH, 7)
        .emit_n(32, OP_PUSH, |_| 1)
        .label(common::LABEL_LOOP)
        .emit(OP_BRPOP2, common::LABEL_END)
        .emit(OP_SWAP, common::NONE)
        .emit(OP_POP, common::NONE)
        .emit(OP_PUSH, 1)
        .emit(OP_POP, common::NONE)
        .emit(OP_JMP, common::LABEL_LOOP)
        .label(common::LABEL_END)
        .emit(OP_HALT, common::NONE);
    let program = asm.build();

    aheui_jit::init_gc_subsystem();
    let _ = aheui_jit::mainloop(&program, common::THRESHOLD);

    let cache = gc_cache().lock();
    let mut node_offsets: Option<Vec<(String, usize)>> = None;
    let mut node_tid: Option<u32> = None;
    let mut state_offsets: Option<Vec<(String, usize)>> = None;
    for descr in cache._cache_size.values() {
        let Some(sd) = descr.as_size_descr() else {
            continue;
        };
        let fields: Vec<(String, usize)> = sd
            .gc_fielddescrs()
            .iter()
            .map(|fd| (fd.field_name().to_string(), fd.offset()))
            .collect();
        eprintln!(
            "SizeDescr size={} gc_managed={} headerless={} tid={} gc_fielddescrs={fields:?}",
            sd.size(),
            sd.is_gc_managed(),
            sd.headerless(),
            sd.type_id(),
        );
        if sd.is_gc_managed()
            && !sd.headerless()
            && sd.size() == NODE_SIZE
            && fields.iter().any(|(_, off)| *off == NODE_NEXT_OFFSET)
        {
            node_offsets = Some(fields.clone());
            node_tid = Some(sd.type_id());
        }
        if fields
            .iter()
            .any(|(name, _)| name.contains("selected_ref") || name.contains("storage_ref"))
        {
            state_offsets = Some(fields);
        }
    }
    drop(cache);

    eprintln!("Node gc_fielddescrs={node_offsets:?}");
    eprintln!("AheuiState gc_fielddescrs={state_offsets:?}");

    let node_offsets = node_offsets.expect("pipeline mint of Node SizeDescr");
    let descr_tid = node_tid.expect("Node SizeDescr type_id");
    assert_eq!(
        node_offsets.iter().map(|(_, off)| *off).collect::<Vec<_>>(),
        vec![NODE_NEXT_OFFSET],
        "Node SizeDescr.gc_fielddescrs must be exactly [NODE_NEXT_OFFSET]; got {node_offsets:?}"
    );
    assert_ne!(descr_tid, 0);
    assert_ne!(descr_tid, u32::MAX);

    let node = alloc_node(val_from_i32(0), std::ptr::null_mut());
    let header_tid = unsafe { (*header_of(node as usize)).type_id() };
    assert_eq!(header_tid, descr_tid);
}
