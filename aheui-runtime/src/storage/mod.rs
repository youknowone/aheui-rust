//! Storage system for Aheui: 28 storage spaces (Stacks, Queue, Port).
//!
//! [`Storage`] selects the linked-list pools from rpaheui's `Storage`.
pub mod linkedlist;
pub mod linkedlist_jit;

pub use linkedlist::{
    LinkedList, ListBase, NODE_NEXT_OFFSET, NODE_SIZE, NODE_VALUE_OFFSET, Node, Port, Queue, Stack,
};

use crate::aheui::{STORAGE_COUNT, VAL_PORT, VAL_QUEUE};
use crate::value::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn val_bits(value: Val) -> u64 {
    // `Val` is one machine word in both backends.
    unsafe { std::mem::transmute_copy(&value) }
}

/// Interpreter hook that allocates a `Node` on MiniMark.
///
/// rpaheui's `linkedlist.py` `Node` is a framework-GC object. Every
/// allocation goes through the collector; there is no Box path.
pub type NodeAllocHook = fn(Val, *mut linkedlist::Node) -> *mut linkedlist::Node;

static NODE_ALLOC_HOOK: AtomicUsize = AtomicUsize::new(0);

pub fn register_node_alloc_hook(hook: NodeAllocHook) {
    NODE_ALLOC_HOOK.store(hook as usize, Ordering::Relaxed);
}

/// Allocate a `Node` as a typed MiniMark nursery object.
///
/// The MiniMark hook must already be installed (`rpaheui` always has its
/// GC). A build that cannot reach the collector must not allocate Nodes.
#[inline(always)]
pub fn alloc_node(value: Val, next: *mut linkedlist::Node) -> *mut linkedlist::Node {
    let hook = NODE_ALLOC_HOOK.load(Ordering::Relaxed);
    if hook == 0 {
        panic!("alloc_node: MiniMark is not initialised (rpaheui always has its GC)");
    }
    let hook: NodeAllocHook = unsafe { std::mem::transmute(hook) };
    hook(value, next)
}

/// Root set for MiniMark extra-root walking and the bigint value walk:
/// the live `Storage` whose port head enumerates interpreter-visible
/// Node objects. Registered by the mainloop via [`set_gc_roots`] after
/// `Storage::refresh_pools`. Zero until set.
static GC_ROOTS: AtomicUsize = AtomicUsize::new(0);

/// Signature of [`BAND_ROOT_WALK_HOOK`].
pub type BandRootWalkHook = fn(&mut dyn FnMut(&mut Val));

/// Optional walker for operand words a caller holds outside the pool chains.
///
/// A caller may keep a pool's top elements somewhere the chains do not reach.
/// Those words are values like any other — a heap value among them is live, and
/// a mode flip has to convert them exactly once — so they belong to the same
/// enumeration, and only the caller can bound which slots are live. Zero when
/// nobody holds any, which is the plain interpreter's case.
pub static BAND_ROOT_WALK_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the live `Storage` as the collection root set. Called once from
/// the mainloop after the storage pointers are refreshed.
pub fn set_gc_roots(storage: *mut Storage) {
    GC_ROOTS.store(storage as usize, Ordering::Relaxed);
}

/// Keeps the mainloop's root publication within the lifetime of its frame.
/// RPython's framework root transformer supplies this scope automatically.
pub struct GcRootsGuard {
    storage: *mut Storage,
}

impl GcRootsGuard {
    /// # Safety
    /// `storage` must remain at this address until the guard is dropped, and
    /// no other mainloop may run concurrently. Aheui has one active root set.
    pub unsafe fn new(storage: *mut Storage) -> Self {
        assert!(!storage.is_null());
        assert_eq!(GC_ROOTS.load(Ordering::Relaxed), 0, "nested Aheui mainloop");
        unsafe { (*storage).refresh_pools() };
        set_gc_roots(storage);
        Self { storage }
    }
}

impl Drop for GcRootsGuard {
    fn drop(&mut self) {
        if GC_ROOTS
            .compare_exchange(
                self.storage as usize,
                0,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            BAND_ROOT_WALK_HOOK.store(0, Ordering::Relaxed);
        }
    }
}

/// Visit every interpreter-owned `Node` pointer slot MiniMark must keep live.
///
/// Today that is only `port.base.head` (`Storage::walk_node_roots`). Null
/// slots are visited so a moving visitor can write a forwarded address back.
pub fn walk_node_root_slots(visit: &mut dyn FnMut(*mut *mut Node)) {
    let storage_addr = GC_ROOTS.load(Ordering::Relaxed);
    if storage_addr == 0 {
        return;
    }
    let storage = unsafe { &mut *(storage_addr as *mut Storage) };
    storage.walk_node_roots(visit);
}

/// Serializes every test that publishes the process-global `GC_ROOTS`.
#[cfg(test)]
pub(crate) fn gc_roots_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(feature = "bigint-backend")]
pub fn walk_bigint_root_values(visit: &mut dyn FnMut(&mut Val)) {
    fn walk_node_chain(mut node: *mut linkedlist::Node, visit: &mut dyn FnMut(&mut Val)) {
        // Deliberately walk to NULL to over-approximate liveness: bounding by
        // `size` would drop the last live node when a pop decrements `size`
        // before committing its `head` store. `chain_digest` bounds instead
        // because it reports an observable rather than deciding liveness.
        while !node.is_null() {
            unsafe {
                visit(&mut (*node).value);
                node = (*node).next;
            }
        }
    }

    let storage_addr = GC_ROOTS.load(Ordering::Relaxed);
    if storage_addr != 0 {
        let storage = unsafe { &mut *(storage_addr as *mut Storage) };
        for i in 0..STORAGE_COUNT {
            if i != VAL_QUEUE && i != VAL_PORT {
                storage.stacks[i].walk_values_mut(visit);
            }
        }
        storage.queue.walk_values_mut(visit);
        walk_node_chain(storage.port.base.head, visit);
        visit(&mut storage.port.last_push);
    }

    let band_hook = BAND_ROOT_WALK_HOOK.load(Ordering::Relaxed);
    if band_hook != 0 {
        let hook: BandRootWalkHook = unsafe { std::mem::transmute(band_hook) };
        hook(visit);
    }

    // Bignum roots come from Storage and from whatever the band hook adds.
    // The collection safepoint is the bignum allocation itself
    // (`alloc_bigint_oldgen`), reached at an aheui op boundary where every
    // live bignum is in a committed Storage node; the just-computed result
    // is not yet a GC object. Node objects are MiniMark-typed and traced
    // from `port.base.head` via the extra-root walker.

    crate::value::walk_bigint_transient_roots(visit);
}

/// Convert every reachable mode-0 raw value into its mode-1 tagged form, once.
///
/// This is the dual-mode flip. It runs on the same root set and under the same
/// safepoint discipline as the bignum collection above: an aheui op boundary
/// where every live value sits in a committed node. Two things are outside
/// that set and are the caller's job:
///
/// * the operands of the op that overflowed, which it has already popped.
///
/// Returns whether a storage was registered. `false` means nothing was
/// converted, and the caller must not treat the flip as done: with no storage
/// the walk reaches no value at all yet reports no error, so a mode switch on
/// top of it leaves every live raw word to be reread as a tagged one.
#[cfg(feature = "bigint-backend")]
#[must_use]
pub fn promote_all_root_values() -> bool {
    if GC_ROOTS.load(Ordering::Relaxed) == 0 {
        return false;
    }
    // Not merely an optimisation: a half-promoted storage cannot be walked by
    // the collector, because an unvisited raw even value is bit-identical to a
    // bigint pointer. See `value::with_no_collect`.
    crate::value::with_no_collect(|| {
        walk_bigint_root_values(&mut |v: &mut Val| crate::value::promote_raw_value(v));
    });
    true
}

// class Storage(object):
//     _immutable_fields_ = ['pools']
//     def __init__(self):
//         pools = []
//         for i in range(0, c.STORAGE_COUNT):
//             if i == c.VAL_QUEUE: pools.append(Queue())
//             elif i == c.VAL_PORT: pools.append(Port())
//             else: pools.append(Stack())
//         self.pools = pools
//     @jit.elidable
//     def __getitem__(self, idx):
//         return self.pools[idx]
//
// Python stores mixed subclass instances in a flat `pools` list, so the
// element type there is the common base. Rust splits the instances up: a flat
// `Stack` array plus dedicated `Queue` / `Port` fields. The `pools`
// indirection array puts the flat list back, holding the address of the
// [`ListBase`] each of the 28 storages embeds -- the same element type the
// Python list has, and a pointer each storage genuinely contains rather than a
// reinterpretation of one storage's address as another's. Polymorphic method
// dispatch still goes through the [`LinkedList`] trait.

#[repr(C)]
pub struct Storage {
    /// Length of the `pools` array (always `STORAGE_COUNT`).  Read only by the
    /// JIT, whose `pool_arrays` declaration names it as the array's length
    /// word: `ARRAYLEN_GC` loads it to re-establish the `len > selected` bound
    /// for the `pools[selected]` element read on each loop entry.  Both its
    /// offset and its `usize` width come from that declaration, so this field
    /// may sit anywhere and moving it moves the load with it.  Immutable after
    /// construction (`pools` is fixed-size).
    pub pools_len: usize,
    /// JIT indirection: `pools[idx]` is the address of the [`ListBase`] the
    /// storage at that index embeds.
    pub pools: [*mut ListBase; STORAGE_COUNT],
    /// Flat array of `Stack` (one per index).
    pub stacks: [Stack; STORAGE_COUNT],
    /// Queue storage (slot `VAL_QUEUE`).
    pub queue: Queue,
    /// Port storage (slot `VAL_PORT`).
    pub port: Port,
}

// SAFETY: raw pointers are only to self.stacks / self.queue, not shared across threads.
unsafe impl Send for Storage {}

impl Default for Storage {
    fn default() -> Self {
        Self::new()
    }
}

impl Storage {
    /// Mutable roots owned by `rpaheui`'s Stack, Queue and Port objects.
    /// Walk the owners, not `pools`: that lookup array contains self-pointers
    /// which must be refreshed after a Rust move.
    fn walk_node_roots(&mut self, visit: &mut dyn FnMut(*mut *mut Node)) {
        visit(std::ptr::addr_of_mut!(self.port.base.head));
    }

    fn empty() -> Self {
        Storage {
            pools_len: STORAGE_COUNT,
            pools: [std::ptr::null_mut(); STORAGE_COUNT],
            stacks: std::array::from_fn(|_| Stack::new()),
            queue: Queue::new(),
            port: Port::new(),
        }
    }

    pub fn new() -> Self {
        let mut storage = Self::empty();
        storage.refresh_pools();
        storage
    }

    /// Native-heap `Storage`. rpaheui `aheui.py` `mainloop` holds `storage`
    /// as its own object (`Storage()`, `selected = storage[0]`), not a
    /// field of the frame; `linkedlist.py` `Stack` / `Queue` / `Port` are
    /// likewise separate. A MiniMark-inlined `Storage` would make
    /// `storage_ref` / `selected_ref` interior pointers, and
    /// `OldGen::contains` is a page-range test so they would pass
    /// `is_managed_heap_object`.
    pub fn new_boxed() -> Box<Self> {
        let mut storage = Box::new(Self::empty());
        storage.refresh_pools();
        storage
    }

    /// Sync the `pools` indirection array to point at `stacks[i]` /
    /// `queue` / `port`. Must be called after `Storage` is moved, because
    /// the pointers are self-referencing.
    ///
    /// Every slot `aheui.py` fills with a non-`Stack` instance has to
    /// be aliased here, or `get_stack_ptr` hands the JIT a decoy
    /// `stacks[idx]` that no other path ever writes: `dispatch_mut` reaches
    /// the real object, so the two views of one storage index drift apart
    /// silently and `OP_SEL`'s `stacksize = len(selected)` reads 0.
    pub fn refresh_pools(&mut self) {
        for i in 0..STORAGE_COUNT {
            self.pools[i] = &mut self.stacks[i].base as *mut ListBase;
        }
        // VAL_QUEUE / VAL_PORT hold their own storage, not a `stacks` entry.
        self.pools[VAL_QUEUE] = &mut self.queue.base as *mut ListBase;
        self.pools[VAL_PORT] = &mut self.port.base as *mut ListBase;
    }

    /// Walk every storage and compare its recorded `size` with the live
    /// contents, returning a description of the first storage that disagrees.
    ///
    /// Stacks and the port hold exactly `size` nodes. The queue is a ring
    /// whose length is `size`.
    ///
    /// The walk is bounded by the expected length, so a chain that loops back
    /// on itself is reported rather than followed forever.
    pub fn check_chains(&self) -> Option<String> {
        for i in 0..STORAGE_COUNT {
            if i == VAL_QUEUE {
                let size = self.queue.base.size as usize;
                let walked = self.queue.iter_values().count();
                if walked != size {
                    return Some(format!("storage[{i}] queue length {walked} != size {size}"));
                }
                continue;
            }
            if i != VAL_PORT {
                let size = self.stacks[i].base.size as usize;
                let walked = self.stacks[i].iter_values().count();
                if walked != size {
                    return Some(format!("storage[{i}] stack length {walked} != size {size}"));
                }
                continue;
            }
            let list = self.dispatch(i);
            let size = list.size();
            let expected = size;
            let mut node = list.head();
            let mut walked = 0usize;
            while !node.is_null() {
                walked += 1;
                if walked > expected {
                    return Some(format!(
                        "storage[{i}] chain longer than size (size={size} expected={expected})"
                    ));
                }
                node = unsafe { (*node).next };
            }
            if walked != expected {
                return Some(format!(
                    "storage[{i}] chain length {walked} != expected {expected} (size={size})"
                ));
            }
        }
        None
    }

    /// Order-sensitive digest of every storage's contents: the index, the
    /// recorded size, and each node's raw `value` word, in chain order.
    ///
    /// Node addresses may change on a MiniMark minor collection but the values
    /// they carry must not, so bracketing a collection with this digest asks
    /// whether the collector is observably the identity on storage. A bigint
    /// `Val` is a MiniMark heap pointer; hashing the raw word stays stable for
    /// those too.
    pub fn chain_digest(&self) -> [u64; STORAGE_COUNT] {
        std::array::from_fn(|i| {
            let list = self.dispatch(i);
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut mix = |word: u64| {
                hash ^= word;
                hash = hash.wrapping_mul(0x1000_0000_01b3);
            };
            mix(list.size() as u64);
            if i == VAL_QUEUE {
                for value in self.queue.iter_values() {
                    mix(val_bits(value));
                }
            } else if i != VAL_PORT {
                for value in self.stacks[i].iter_values() {
                    mix(val_bits(value));
                }
            } else {
                let mut node = list.head();
                // Digest only the live prefix. Nodes past `size` are stale tail
                // left over from a pop whose `head` store the JIT has not yet
                // committed; the collector is free to reuse them, so including
                // them would report a change that is not observable.
                let mut budget = list.size();
                while !node.is_null() && budget > 0 {
                    mix(unsafe { *(node as *const u64) });
                    node = unsafe { (*node).next };
                    budget -= 1;
                }
            }
            hash
        })
    }

    /// The live prefix of one storage's values, in chain order — the same
    /// range [`Self::chain_digest`] hashes, so a digest mismatch can be
    /// resolved to the exact index that changed.
    pub fn chain_values(&self, idx: usize) -> Vec<u64> {
        if idx == VAL_QUEUE {
            return self.queue.iter_values().map(val_bits).collect();
        }
        if idx != VAL_PORT {
            return self.stacks[idx].iter_values().map(val_bits).collect();
        }
        let list = self.dispatch(idx);
        let mut budget = list.size();
        let mut node = list.head();
        let mut out = Vec::with_capacity(budget);
        while !node.is_null() && budget > 0 {
            out.push(unsafe { *(node as *const u64) });
            node = unsafe { (*node).next };
            budget -= 1;
        }
        out
    }

    // @jit.elidable
    // def __getitem__(self, idx):
    //     return self.pools[idx]
    //
    // Rust needs two entry points: a thin raw-pointer version used by
    // the JIT (`get_list_ptr`) and a polymorphic trait-object version
    // used by the interpreter for correct `Queue` / `Port` dispatch.
    #[inline(always)]
    pub fn get_list_ptr(&mut self, idx: usize) -> *mut ListBase {
        debug_assert!(idx < STORAGE_COUNT);
        self.pools[idx]
    }

    /// Polymorphic `storage[idx]` — returns `&dyn LinkedList`.
    pub fn dispatch(&self, idx: usize) -> &dyn LinkedList {
        if idx == VAL_QUEUE {
            &self.queue
        } else if idx == VAL_PORT {
            &self.port
        } else {
            &self.stacks[idx]
        }
    }

    /// Polymorphic `storage[idx]` — returns `&mut dyn LinkedList`.
    pub fn dispatch_mut(&mut self, idx: usize) -> &mut dyn LinkedList {
        if idx == VAL_QUEUE {
            &mut self.queue
        } else if idx == VAL_PORT {
            &mut self.port
        } else {
            &mut self.stacks[idx]
        }
    }

    // Convenience accessors for tests / I/O paths that need a concrete
    // subclass rather than polymorphic dispatch.
    pub fn stack(&self, idx: usize) -> &Stack {
        &self.stacks[idx]
    }
    pub fn stack_mut(&mut self, idx: usize) -> &mut Stack {
        &mut self.stacks[idx]
    }
    pub fn queue(&self) -> &Queue {
        &self.queue
    }
    pub fn queue_mut(&mut self) -> &mut Queue {
        &mut self.queue
    }
    pub fn port(&self) -> &Port {
        &self.port
    }
    pub fn port_mut(&mut self) -> &mut Port {
        &mut self.port
    }

    /// Length of the storage at `idx` — `len(storage[idx])` in Python.
    pub fn len_at(&self, idx: usize) -> usize {
        self.dispatch(idx).__len__()
    }

    /// Restore linked-list heads from JIT guard failure values. Rust-only
    /// — the JIT materializes virtualized `Node` chains back into the
    /// real storage on bridge entry.
    pub fn restore_heads(&mut self, storage_layout: &[(usize, usize)], heads: &[i64]) {
        for (i, &(sidx, _)) in storage_layout.iter().enumerate() {
            if let Some(&head_raw) = heads.get(i) {
                let list = unsafe { &mut *self.pools[sidx] };
                list.head = head_raw as *mut linkedlist::Node;
                let mut count = 0usize;
                let mut cur = list.head;
                while !cur.is_null() {
                    count += 1;
                    cur = unsafe { (*cur).next };
                }
                list.size = count as u32;
            }
        }
    }

    /// JIT capability checks — always true for linked-list backends.
    pub fn all_values_small(&self) -> bool {
        true
    }

    #[cfg(not(feature = "bigint-backend"))]
    #[inline(always)]
    pub fn all_jit_compatible(&self) -> bool {
        true
    }

    #[cfg(feature = "bigint-backend")]
    #[inline(always)]
    pub fn all_jit_compatible(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;

    struct RootTestGuard {
        _lock: MutexGuard<'static, ()>,
    }

    impl RootTestGuard {
        fn new() -> Self {
            let lock = super::gc_roots_test_lock();
            GC_ROOTS.store(0, Ordering::Relaxed);
            BAND_ROOT_WALK_HOOK.store(0, Ordering::Relaxed);
            RootTestGuard { _lock: lock }
        }
    }

    impl Drop for RootTestGuard {
        fn drop(&mut self) {
            GC_ROOTS.store(0, Ordering::Relaxed);
            BAND_ROOT_WALK_HOOK.store(0, Ordering::Relaxed);
        }
    }

    #[test]
    fn node_root_walk_rewrites_every_owner_without_pool_aliases() {
        let _guard = RootTestGuard::new();
        let mut storage = Storage::new();
        // Deliberately discard the lookup aliases: the storage fields own roots.
        storage.pools.fill(std::ptr::null_mut());
        let marker = 0x10 as *mut Node;
        let mut slots = Vec::new();
        storage.walk_node_roots(&mut |slot| {
            assert!(!slots.contains(&slot), "a root slot was visited twice");
            slots.push(slot);
            unsafe { *slot = marker };
        });
        // Only the port still holds a node chain. Stacks and the queue
        // store values in buffers.
        assert_eq!(slots.len(), 1);
        assert_eq!(storage.port.base.head, marker);
        // These two unused Stack instances are not the queue and port owners.
        assert!(storage.stacks[VAL_QUEUE].base.head.is_null());
        assert!(storage.stacks[VAL_PORT].base.head.is_null());
    }

    #[test]
    fn root_scope_clears_publications_on_normal_exit_and_unwind() {
        let _guard = RootTestGuard::new();
        fn band_hook(_: &mut dyn FnMut(&mut Val)) {}
        for unwind in [false, true] {
            let result = std::panic::catch_unwind(|| {
                let mut storage = Storage::new();
                let _roots = unsafe { GcRootsGuard::new(&mut storage) };
                assert_eq!(
                    GC_ROOTS.load(Ordering::Relaxed),
                    &mut storage as *mut _ as usize
                );
                for i in 0..STORAGE_COUNT {
                    let owner = storage.dispatch_mut(i).base_mut() as *mut _;
                    assert_eq!(storage.pools[i], owner);
                }
                BAND_ROOT_WALK_HOOK
                    .store(band_hook as BandRootWalkHook as usize, Ordering::Relaxed);
                if unwind {
                    panic!("exercise root unwinding");
                }
            });
            assert_eq!(result.is_err(), unwind);
            assert_eq!(GC_ROOTS.load(Ordering::Relaxed), 0);
            assert_eq!(BAND_ROOT_WALK_HOOK.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn test_storage_init() {
        let storage = Storage::new();
        assert_eq!(storage.stacks.len(), STORAGE_COUNT);
        assert_eq!(storage.stack(0).__len__(), 0);
        assert_eq!(storage.queue().__len__(), 0);
        assert_eq!(storage.port().__len__(), 0);
    }

    #[test]
    fn test_storage_queue_dispatch() {
        // Queue polymorphic dispatch goes through LinkedList trait.
        let mut storage = Storage::new();
        let q = storage.dispatch_mut(VAL_QUEUE);
        q.push(val_from_i32(1));
        q.push(val_from_i32(2));
        q.push(val_from_i32(3));
        // Queue.add pops twice from front (r1=1, r2=2), pushes r2+r1=3 to back.
        // Remaining queue is [3 (original), 3 (computed)].
        q.add();
        assert_eq!(q.__len__(), 2);
        assert_eq!(val_to_i64(&q.pop()), 3);
        assert_eq!(val_to_i64(&q.pop()), 3);
    }

    /// The dual-mode flip has to reach every live value, and one of them —
    /// `port.last_push` — lives outside every node chain. Asserted through the
    /// walk itself, so a holder added to `Storage` later without being added
    /// to the walk fails here.
    #[cfg(feature = "bigint-backend")]
    #[test]
    fn test_promote_all_root_values_reaches_every_holder() {
        use crate::value::val_from_raw_i64;

        let _guard = RootTestGuard::new();

        let mut storage = Storage::new();
        storage.refresh_pools();
        set_gc_roots(&mut storage as *mut Storage);

        let stack_idx = (0..STORAGE_COUNT)
            .find(|&idx| idx != VAL_QUEUE && idx != VAL_PORT)
            .unwrap();
        // Past the small range, so the heap-bigint arm of the promotion is
        // exercised and not only the retag.
        const BIG: i64 = (1i64 << 62) + 7;

        storage.dispatch_mut(stack_idx).push(val_from_raw_i64(-5));
        storage.dispatch_mut(stack_idx).push(val_from_raw_i64(BIG));
        storage.dispatch_mut(VAL_QUEUE).push(val_from_raw_i64(11));
        // Port nodes need MiniMark (`alloc_node`). `last_push` is the
        // off-chain holder the walk must still reach.
        storage.port.last_push = val_from_raw_i64(17);

        assert!(
            promote_all_root_values(),
            "no roots were installed, so the walk below is over an untouched \
             storage rather than a promoted one"
        );

        let mut seen = Vec::new();
        walk_bigint_root_values(&mut |v: &mut Val| seen.push(v.try_to_i64()));
        for want in [BIG, -5, 11, 17] {
            assert!(
                seen.contains(&Some(want)),
                "promotion did not reach {want}; walked {seen:?}"
            );
        }
    }

    /// The flip allocates — every value past ±2^62 boxes — and
    /// `alloc_bigint_oldgen` collects *before* each allocation. A collection
    /// there walks a storage whose unvisited values are still raw words, and a
    /// raw even number is bit-identical to a bigint pointer, so it would be
    /// followed. Pinned with a hook that mimics that allocator.
    #[cfg(feature = "bigint-backend")]
    #[test]
    fn test_promote_all_root_values_suppresses_collection() {
        use crate::value::{AheuiBigInt, val_from_raw_i64};

        static COLLECTS: AtomicUsize = AtomicUsize::new(0);

        fn counting_collect() {
            COLLECTS.fetch_add(1, Ordering::Relaxed);
        }

        // The shape of `alloc_bigint_oldgen`: collect, then allocate.
        fn collecting_alloc(v: AheuiBigInt) -> *mut AheuiBigInt {
            crate::value::maybe_collect_bigints();
            Box::into_raw(Box::new(v))
        }

        let _guard = RootTestGuard::new();
        COLLECTS.store(0, Ordering::Relaxed);
        crate::value::register_bigint_maybe_collect_hook(counting_collect);
        crate::value::register_bigint_alloc_hook(collecting_alloc);

        // Control first: a zero below has to mean "suppressed", not "hook was
        // never wired" — those two produce the same count.
        crate::value::maybe_collect_bigints();
        assert_eq!(
            COLLECTS.load(Ordering::Relaxed),
            1,
            "collect hook is not wired, so the count below would prove nothing"
        );

        let mut storage = Storage::new();
        storage.refresh_pools();
        set_gc_roots(&mut storage as *mut Storage);
        let stack_idx = (0..STORAGE_COUNT)
            .find(|&idx| idx != VAL_QUEUE && idx != VAL_PORT)
            .unwrap();
        // Past ±2^62, so promoting it must box and therefore must allocate.
        storage
            .dispatch_mut(stack_idx)
            .push(val_from_raw_i64((1i64 << 62) + 7));

        let before = COLLECTS.load(Ordering::Relaxed);
        // The second way a zero below could prove nothing: a promotion that
        // returned early because no roots were installed allocates nothing, so
        // it cannot collect either. The hook control above does not cover this
        // one — it says the counter works, not that anything ran.
        assert!(
            promote_all_root_values(),
            "no roots were installed, so nothing was promoted and a zero count \
             below would mean nothing"
        );
        let fired = COLLECTS.load(Ordering::Relaxed) - before;

        crate::value::bigint::clear_bigint_hooks_for_test();
        assert_eq!(
            fired, 0,
            "collection fired while the storage was half promoted"
        );
    }

    #[test]
    fn test_unused_stack_has_no_buffer_until_first_push() {
        let mut storage = Storage::new();
        let stack_idx = (0..STORAGE_COUNT)
            .find(|&idx| idx != VAL_QUEUE && idx != VAL_PORT)
            .unwrap();
        assert!(storage.stack(stack_idx).buf.is_null());
        assert_eq!(storage.stack(stack_idx).cap, 0);

        const STACK_VALUES: i32 = 1_000;
        for value in 0..STACK_VALUES {
            storage.stack_mut(stack_idx).push(val_from_i32(value));
        }
        assert!(!storage.stack(stack_idx).buf.is_null());
        assert_eq!(storage.stack(stack_idx).cap, linkedlist::STACK_CAP);
        assert_eq!(storage.stack(stack_idx).__len__(), STACK_VALUES as usize);
        for expected in (0..STACK_VALUES).rev() {
            assert_eq!(
                val_to_i64(&storage.stack_mut(stack_idx).pop()),
                expected as i64
            );
        }
        assert_eq!(storage.stack(stack_idx).__len__(), 0);

        const QUEUE_VALUES: i32 = 1_000;
        for value in 0..QUEUE_VALUES {
            storage.queue_mut().push(val_from_i32(value));
        }
        assert_eq!(storage.queue().__len__(), QUEUE_VALUES as usize);
        for expected in 0..QUEUE_VALUES {
            assert_eq!(val_to_i64(&storage.queue_mut().pop()), expected as i64);
        }
        assert_eq!(storage.queue().__len__(), 0);
    }
}
