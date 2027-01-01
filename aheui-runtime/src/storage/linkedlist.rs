//! Storage objects from `rpaheui/aheui/storage/linkedlist.py`.
//! `LinkedList` supplies the shared methods; Stack, Queue and Port embed
//! `ListBase` and override push, dup, _get_2_values and _put_value.
use super::alloc_node;
use crate::value::*;

#[repr(C)]
pub struct Node {
    pub value: Val,
    pub next: *mut Node,
}

/// Swap the values of the first two nodes in a chain the storage's length
/// guard has proved holds them.
///
/// `Stack`, `Queue`, and `Port` share this operation; keeping the pointer
/// mutation here gives the interpreter and generated JIT one implementation.
pub(super) fn swap_nodes_known_two(node1: *mut Node) {
    let node2 = unsafe { (*node1).next };
    // Read-then-write through the raw pointers rather than `std::mem::swap`,
    // which would need a `&mut` to each node at once and is undefined the
    // moment they are the same node. Nothing here can rule that out — a chain
    // whose head links to itself is exactly the shape the collector's
    // forwarding is capable of producing when it goes wrong, and this runs on
    // the recovery paths that would be diagnosing it. The `allow` is what
    // keeps a lint from rewriting this back into that `&mut` pair.
    #[allow(clippy::manual_swap)]
    unsafe {
        let value = (*node1).value;
        (*node1).value = (*node2).value;
        (*node2).value = value;
    }
}

/// Layout constants for JIT access to `Node` fields. RPython derives these
/// via `symbolic.get_size` / `symbolic.get_field_token`; we hard-code them
/// next to the `#[repr(C)]` struct.
pub const NODE_SIZE: usize = std::mem::size_of::<Node>();
pub const NODE_VALUE_OFFSET: usize = 0;
pub const NODE_NEXT_OFFSET: usize = 8;

#[repr(C)]
pub struct ListBase {
    pub head: *mut Node,
    /// The element count.  `u32`, not `usize`, so the JIT's field descr is
    /// sub-word and `intbounds` can bound a load of it: with no upper bound a
    /// depth `+ 1` may overflow, the sum goes rangeless, and every re-check of
    /// the depth has to be guarded again.  A list is a chain of 16-byte nodes,
    /// so 2^32 elements is 64 GiB of nodes.
    pub size: u32,
}

/// Remove and return the head element shared by all linked-list storages.
pub fn pop_base(list: &mut ListBase) -> Val {
    assert!(!list.head.is_null(), "pop from empty linked list");
    pop_base_known_nonempty(list)
}

/// Pop after the storage's length guard has proved the head exists.
pub(super) fn pop_base_known_nonempty(list: &mut ListBase) -> Val {
    let node = list.head;
    let next = unsafe { (*node).next };
    let value = unsafe { (*node).value };
    list.head = next;
    list.size -= 1;
    // rpaheui `linkedlist.py` `LinkedList.pop` unlinks the head and
    // `del node`; the framework GC reclaims it.
    value
}

/// Swap the first two values shared by all linked-list storages.
pub fn swap_base(list: &mut ListBase) {
    assert!(!list.head.is_null(), "swap on empty linked list");
    let node2 = unsafe { (*list.head).next };
    assert!(!node2.is_null(), "swap on <2 elements");
    swap_base_known_two(list);
}

/// Swap after the storage's length guard has proved two nodes exist.
pub(super) fn swap_base_known_two(list: &mut ListBase) {
    swap_nodes_known_two(list.head);
}

impl ListBase {
    pub fn new() -> Self {
        ListBase {
            head: std::ptr::null_mut(),
            size: 0,
        }
    }
}

impl Default for ListBase {
    fn default() -> Self {
        Self::new()
    }
}

pub trait LinkedList {
    /// The inlined base every storage embeds as its leading field. The
    /// accessors below derive from it once, so no subclass repeats them over
    /// its own copy of the two fields.
    fn base(&self) -> &ListBase;
    fn base_mut(&mut self) -> &mut ListBase;

    // __slots__ accessors
    fn head(&self) -> *mut Node {
        self.base().head
    }
    fn size(&self) -> usize {
        self.base().size as usize
    }

    // Subclass-supplied (Python: overridden in Stack/Queue/Port).
    fn push(&mut self, value: Val);
    fn dup(&mut self);
    fn _get_2_values(&mut self) -> (Val, Val);
    fn _put_value(&mut self, value: Val);

    fn __len__(&self) -> usize {
        self.size()
    }

    fn pop(&mut self) -> Val {
        pop_base(self.base_mut())
    }

    fn swap(&mut self) {
        swap_base(self.base_mut());
    }

    fn add(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_add(r2, r1));
    }

    fn sub(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_sub(r2, r1));
    }

    fn mul(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_mul(r2, r1));
    }

    fn div(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_div(r2, r1));
    }

    // Python name is `mod`; Rust reserves that keyword, so use `modulo`.
    fn modulo(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_mod(r2, r1));
    }

    fn cmp(&mut self) {
        let (r1, r2) = self._get_2_values();
        self._put_value(crate::band::band_val_cmp(r2, r1));
    }
}

/// Power-of-two stack capacity, same bound as the AOT `MAX_STACK` and the
/// queue ring. First use allocates; unused stacks stay a null `buf`.
pub const STACK_CAP: u32 = 65536;

/// Fixed-capacity value array. Like Storage.pools, the owner keeps this
/// block stable for its lifetime. The descriptor carries both offsets
/// (jtransform.py rewrite_op_getarraysize). Putting items first permits
/// a scaled register offset without an extra add on every indexed access.
/// Tagged bigint roots are still visited only in the live part of the array.
#[repr(C)]
pub struct ValBuffer {
    pub items: [Val; STACK_CAP as usize],
    pub capacity: usize,
}

#[cfg(feature = "jit")]
impl majit_metainterp::HasGcTypeId for ValBuffer {
    // Native storage owns the block. No JIT NEW_ARRAY allocates it.
    const GC_TYPE_ID: u32 = majit_ir::descr::UNSET_GC_TYPE_ID;
}

const _: () = assert!(STACK_CAP == QUEUE_CAP);

fn alloc_val_buf() -> *mut ValBuffer {
    // Val is an i64 or its transparent wrapper. All bit patterns are valid,
    // and only slots in the live range are interpreted as tagged values.
    let mut buf = unsafe { Box::<ValBuffer>::new_zeroed().assume_init() };
    buf.capacity = STACK_CAP as usize;
    Box::into_raw(buf)
}

/// LIFO storage. Values live in a buffer allocated on first push, matching
/// the AOT compiler's per-stack array rather than a node chain.
/// `base.size` is the JIT-visible depth; `base.head` is unused.
#[repr(C)]
pub struct Stack {
    pub base: ListBase,
    pub buf: *mut ValBuffer,
    pub cap: u32,
}

impl Default for Stack {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        if !self.buf.is_null() {
            // SAFETY: alloc_val_buf transfers sole ownership to this storage.
            unsafe { drop(Box::from_raw(self.buf)) };
            self.buf = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Stack {
    pub fn new() -> Self {
        Stack {
            base: ListBase::new(),
            buf: std::ptr::null_mut(),
            cap: 0,
        }
    }

    pub fn ensure_buf(&mut self) {
        if self.cap != 0 {
            return;
        }
        self.buf = alloc_val_buf();
        self.cap = STACK_CAP;
    }

    fn slot(&self, index: u32) -> *mut Val {
        unsafe {
            std::ptr::addr_of_mut!((*self.buf).items)
                .cast::<Val>()
                .add(index as usize)
        }
    }

    pub fn iter_values(&self) -> impl Iterator<Item = Val> + '_ {
        (0..self.base.size).map(|i| unsafe { *self.slot(i) })
    }

    pub fn walk_values_mut(&mut self, visit: &mut dyn FnMut(&mut Val)) {
        for i in 0..self.base.size {
            visit(unsafe { &mut *self.slot(i) });
        }
    }
}

impl LinkedList for Stack {
    fn base(&self) -> &ListBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut ListBase {
        &mut self.base
    }

    fn pop(&mut self) -> Val {
        assert!(self.base.size > 0, "pop from empty stack");
        self.base.size -= 1;
        unsafe { *self.slot(self.base.size) }
    }

    fn swap(&mut self) {
        assert!(self.base.size >= 2, "swap on <2 elements");
        unsafe {
            let a = self.slot(self.base.size - 1);
            let b = self.slot(self.base.size - 2);
            let tmp = *a;
            *a = *b;
            *b = tmp;
        }
    }

    fn push(&mut self, value: Val) {
        self.ensure_buf();
        assert!(self.base.size < STACK_CAP, "stack overflow");
        let rooted = value;
        let mut root = rooted;
        with_bigint_transient_root(&mut root, || {
            unsafe {
                *self.slot(self.base.size) = rooted;
            }
            self.base.size += 1;
            maybe_collect_bigints();
        });
    }

    fn dup(&mut self) {
        assert!(self.base.size > 0, "dup on empty stack");
        let top = unsafe { *self.slot(self.base.size - 1) };
        self.push(top);
    }

    fn _get_2_values(&mut self) -> (Val, Val) {
        let r1 = self.pop();
        assert!(self.base.size > 0, "_get_2_values on <2 elements");
        let r2 = unsafe { *self.slot(self.base.size - 1) };
        (r1, r2)
    }

    fn _put_value(&mut self, value: Val) {
        let rooted = value;
        let mut root = rooted;
        with_bigint_transient_root(&mut root, || {
            unsafe {
                *self.slot(self.base.size - 1) = rooted;
            }
            maybe_collect_bigints();
        });
    }
}

/// Power-of-two ring capacity. Large enough that aheui.aheui guests stay
/// inside it, so the JIT can treat the mask as a constant and never grow.
pub const QUEUE_CAP: u32 = 65536;
pub const QUEUE_MASK: u32 = QUEUE_CAP - 1;

/// FIFO storage. Values live in a fixed ring, matching the AOT compiler's
/// `VecDeque<Int>` rather than a sentinel-linked node chain.
/// `base.size` is the JIT-visible depth; `base.head` is unused.
#[repr(C)]
pub struct Queue {
    pub base: ListBase,
    pub buf: *mut ValBuffer,
    pub cap: u32,
    pub front: u32,
}

impl Default for Queue {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if !self.buf.is_null() {
            // SAFETY: alloc_val_buf transfers sole ownership to this storage.
            unsafe { drop(Box::from_raw(self.buf)) };
            self.buf = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Queue {
    pub fn new() -> Self {
        Queue {
            base: ListBase::new(),
            buf: alloc_val_buf(),
            cap: QUEUE_CAP,
            front: 0,
        }
    }

    fn slot(&self, offset: u32) -> *mut Val {
        let idx = (self.front.wrapping_add(offset)) & QUEUE_MASK;
        unsafe {
            std::ptr::addr_of_mut!((*self.buf).items)
                .cast::<Val>()
                .add(idx as usize)
        }
    }

    pub fn iter_values(&self) -> impl Iterator<Item = Val> + '_ {
        (0..self.base.size).map(|offset| unsafe { *self.slot(offset) })
    }

    pub fn walk_values_mut(&mut self, visit: &mut dyn FnMut(&mut Val)) {
        for offset in 0..self.base.size {
            visit(unsafe { &mut *self.slot(offset) });
        }
    }
}

impl LinkedList for Queue {
    fn base(&self) -> &ListBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut ListBase {
        &mut self.base
    }

    fn pop(&mut self) -> Val {
        assert!(self.base.size > 0, "pop from empty queue");
        let value = unsafe { *self.slot(0) };
        self.front = (self.front + 1) & QUEUE_MASK;
        self.base.size -= 1;
        value
    }

    fn swap(&mut self) {
        assert!(self.base.size >= 2, "swap on <2 elements");
        unsafe {
            let a = self.slot(0);
            let b = self.slot(1);
            let tmp = *a;
            *a = *b;
            *b = tmp;
        }
    }

    fn push(&mut self, value: Val) {
        assert!(self.base.size < QUEUE_CAP, "queue overflow");
        unsafe {
            *self.slot(self.base.size) = value;
        }
        self.base.size += 1;
    }

    fn dup(&mut self) {
        assert!(self.base.size > 0, "dup on empty queue");
        assert!(self.base.size < QUEUE_CAP, "queue overflow");
        let front = unsafe { *self.slot(0) };
        self.front = (self.front + QUEUE_CAP - 1) & QUEUE_MASK;
        unsafe {
            *self.slot(0) = front;
        }
        self.base.size += 1;
    }

    fn _get_2_values(&mut self) -> (Val, Val) {
        let r1 = self.pop();
        let r2 = self.pop();
        (r1, r2)
    }

    fn _put_value(&mut self, value: Val) {
        self.push(value);
    }
}

#[repr(C)]
pub struct Port {
    pub base: ListBase,
    pub last_push: Val,
}

/// The three storages embed `ListBase` as their leading field, and the JIT
/// depends on it: an access spelled `queue.head` is resolved against the struct
/// that declares `head`, and the resulting offset is applied to the pointer the
/// access already had.  That names the right word only if the base starts at
/// zero.  `lltype.py` admits an inlined substructure on the same terms.
///
/// Declaring the shared fields once is stronger than asserting three
/// independently-written layouts agree on their offsets and widths: such an
/// assert can only report a drift after the fact, whereas one declaration of
/// `head` and `size` leaves nothing to drift.
const _: () = assert!(
    core::mem::offset_of!(Stack, base) == 0
        && core::mem::offset_of!(Queue, base) == 0
        && core::mem::offset_of!(Port, base) == 0,
);

impl Default for Port {
    fn default() -> Self {
        Self::new()
    }
}

impl Port {
    pub fn new() -> Self {
        Port {
            base: ListBase::new(),
            last_push: val_from_i32(0),
        }
    }
}

impl LinkedList for Port {
    fn base(&self) -> &ListBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut ListBase {
        &mut self.base
    }

    fn push(&mut self, value: Val) {
        let rooted = value;
        let mut root = rooted;
        with_bigint_transient_root(&mut root, || {
            let node = alloc_node(rooted, self.base.head);
            self.base.head = node;
            self.base.size += 1;
            self.last_push = rooted;
            maybe_collect_bigints();
        });
    }

    fn dup(&mut self) {
        self.push(self.last_push);
    }

    fn _get_2_values(&mut self) -> (Val, Val) {
        let r1 = self.pop();
        assert!(!self.base.head.is_null(), "_get_2_values on <2 elements");
        let r2 = unsafe { (*self.base.head).value };
        (r1, r2)
    }

    fn _put_value(&mut self, value: Val) {
        unsafe {
            (*self.base.head).value = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stack_basic() {
        let mut s = Stack::new();
        s.push(val_from_i32(10));
        s.push(val_from_i32(20));
        assert_eq!(val_to_i64(&s.pop()), 20);
        assert_eq!(val_to_i64(&s.pop()), 10);
    }

    #[test]
    fn test_stack_add() {
        let mut s = Stack::new();
        s.push(val_from_i32(10));
        s.push(val_from_i32(3));
        // add: r1=3, r2=10, result=13, replaces top
        s.add();
        assert_eq!(s.base.size, 1);
        assert_eq!(val_to_i64(&s.pop()), 13);
    }

    #[test]
    fn test_stack_dup_swap() {
        let mut s = Stack::new();
        s.push(val_from_i32(5));
        s.dup();
        assert_eq!(s.base.size, 2);
        s.push(val_from_i32(7));
        s.swap();
        assert_eq!(val_to_i64(&s.pop()), 5);
        assert_eq!(val_to_i64(&s.pop()), 7);
    }

    #[test]
    fn test_queue_basic() {
        let mut q = Queue::new();
        q.push(val_from_i32(1));
        q.push(val_from_i32(2));
        q.push(val_from_i32(3));
        assert_eq!(val_to_i64(&q.pop()), 1);
        assert_eq!(val_to_i64(&q.pop()), 2);
    }

    #[test]
    fn test_queue_add() {
        let mut q = Queue::new();
        q.push(val_from_i32(10));
        q.push(val_from_i32(3));
        // add: r1=10 (front), r2=3 (front), result=13 pushed to back
        q.add();
        assert_eq!(q.base.size, 1);
        assert_eq!(val_to_i64(&q.pop()), 13);
    }
}
