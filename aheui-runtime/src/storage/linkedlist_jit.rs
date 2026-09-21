//! Monomorphic JIT helpers for LinkedList storage ops.
//!
//! aheuinterpreter's mainloop branches on the `is_queue` / `is_port` JIT
//! greens at each storage-op site to dispatch monomorphically through
//! these helpers; the trace IR then sees concrete reads / writes on
//! `*mut Stack` / `*mut Queue` instead of the polymorphic
//! `&dyn LinkedList` call which `#[jit_interp]` silent-skips.
//!
//! Port slot (`VAL_PORT`) keeps the trait-object path: it is the I/O
//! storage and not on the inner hot path.
//!
//! The arg type is `usize` (raw pointer reinterpreted as integer), not
//! `*mut Stack` / `*mut Queue`. The JIT macro carries stack handles in the
//! ref register bank and uses explicit `ref(Stack)` metadata on inline helpers
//! to lower field access without changing the concrete Rust ABI.

use super::linkedlist::{LinkedList, ListBase, Stack};
use crate::value::*;

// Stack helpers. Inlined array: `buf[size]`, allocated on first push.
// `ListBase::head` is declared so the inlined prefix still occupies the
// leading pointer slot; stack/queue ops do not load it.

#[inline(never)]
pub fn stack_overflow(_stack: usize) {
    panic!("stack overflow");
}

#[inline(never)]
pub fn stack_ensure_buf(stack: usize) {
    unsafe { (*(stack as *mut Stack)).ensure_buf() }
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Stack::cap => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        stack_ensure_buf => residual_void,
        stack_overflow => residual_void,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_push(stack: usize, value: Val) {
    let size = stack.size;
    // `cap` is 0 (no buffer) or 65536. Equal to `size` on the first push
    // and when the buffer is full, so one comparison covers both paths.
    if size == stack.cap {
        if stack.cap == 0u32 {
            stack_ensure_buf(stack);
        } else {
            stack_overflow(stack);
        }
    }
    stack.buf[size] = value;
    stack.size = size + 1u32;
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_pop(stack: usize) -> Val {
    let size = stack.size - 1u32;
    let value = stack.buf[size];
    stack.size = size;
    value
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_swap(stack: usize) {
    let size = stack.size;
    let a = stack.buf[size - 1u32];
    let b = stack.buf[size - 2u32];
    stack.buf[size - 1u32] = b;
    stack.buf[size - 2u32] = a;
}

// Concrete ABI shim for the graph-pipeline
// `linkedlist::pop_base_known_nonempty` jitcode.
#[inline(always)]
pub fn pop_base_known_nonempty(list: usize) -> Val {
    unsafe { super::linkedlist::pop_base_known_nonempty(&mut *(list as *mut ListBase)) }
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_add => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_add(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    let sum = (r2 >> 1) + (r1 >> 1);
    stack.buf[i2] = if ((r1 & r2) & 1 != 0) & (((sum << 1) >> 1) == sum) {
        val_retag_small(sum)
    } else {
        val_add(r2, r1)
    };
    stack.size = i1;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_add => elidable_int,
    },
    native_int_binops = { val_add => IntAdd },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_add(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = val_add(r2, r1);
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_sub => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_sub(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    let diff = (r2 >> 1) - (r1 >> 1);
    stack.buf[i2] = if ((r1 & r2) & 1 != 0) & (((diff << 1) >> 1) == diff) {
        val_retag_small(diff)
    } else {
        val_sub(r2, r1)
    };
    stack.size = i1;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_sub => elidable_int,
    },
    native_int_binops = { val_sub => IntSub },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_sub(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = val_sub(r2, r1);
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_mul => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_mul(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    // Native smallint mul fast path: untag, sign-extend each operand to 32
    // bits so the i64 product can never overflow, multiply, and re-tag —
    // falling back to val_mul when an operand is a bigint or exceeds the
    // ±2^31 fast range.
    let av = r2 >> 1;
    let bv = r1 >> 1;
    let av32 = (av << 32) >> 32;
    let bv32 = (bv << 32) >> 32;
    let prod = av32 * bv32;
    stack.buf[i2] =
        if ((r1 & r2) & 1 != 0) & (av32 == av) & (bv32 == bv) & (((prod << 1) >> 1) == prod) {
            val_retag_small(prod)
        } else {
            val_mul(r2, r1)
        };
    stack.size = i1;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_mul => elidable_int,
    },
    native_int_binops = { val_mul => IntMul },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_mul(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = val_mul(r2, r1);
    stack.size = i1;
}

#[inline(always)]
pub fn stack_div(stack: usize) {
    unsafe { (*(stack as *mut Stack)).div() }
}

#[inline(always)]
pub fn stack_mod(stack: usize) {
    unsafe { (*(stack as *mut Stack)).modulo() }
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Stack::cap => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        stack_ensure_buf => residual_void,
        stack_overflow => residual_void,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_dup(stack: usize) {
    let size = stack.size;
    if size == stack.cap {
        if stack.cap == 0u32 {
            stack_ensure_buf(stack);
        } else {
            stack_overflow(stack);
        }
    }
    let top_val = stack.buf[size - 1u32];
    stack.buf[size] = top_val;
    stack.size = size + 1u32;
}

// Concrete ABI shim for the graph-pipeline `linkedlist::swap_base_known_two`
// jitcode.
#[inline(always)]
pub fn swap_base_known_two(list: usize) {
    unsafe { super::linkedlist::swap_base_known_two(&mut *(list as *mut ListBase)) }
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_ge_jit => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_cmp(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = if (r1 & r2) & 1 != 0 {
        val_retag_small((r2 >= r1) as i64)
    } else {
        val_ge_jit(r2, r1)
    };
    stack.size = i1;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_cmp(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = (r2 >= r1) as i64;
    stack.size = i1;
}

// JIT-callable wrappers for node allocation and value arithmetic.
//
// These expose the storage nursery and value arithmetic to the JIT's
// field-level IR path.  `alloc_node_jit` / `free_node_jit` use `usize`
// (Ref-bank) for node pointers; `val_*_jit` use `i64` (Int-bank) for
// Val, matching the JIT's register banks.

/// Allocate a Node from the shared node nursery.
/// JIT type: `(Val value, usize next) -> usize new_node`.
#[inline(always)]
pub fn alloc_node_jit(value: Val, next: usize) -> usize {
    super::alloc_node(value, next as *mut super::linkedlist::Node) as usize
}

/// Return a Node to the nursery free list.
/// JIT type: `(usize node) -> void`.
#[inline(always)]
pub fn free_node_jit(node: usize) {
    super::free_node(node as *mut super::linkedlist::Node)
}

/// `val_ge` wrapper returning Val (0 or 1) instead of bool.
/// JIT type: `(Val, Val) -> Val`.
#[inline(always)]
pub fn val_ge_jit(a: Val, b: Val) -> Val {
    if val_ge(&a, &b) {
        val_from_i32(1)
    } else {
        val_from_i32(0)
    }
}

// Queue helpers. Inlined ring: `buf[(head+off) & MASK]`, constant cap.

#[inline(never)]
pub fn queue_overflow(_queue: usize) {
    panic!("queue overflow");
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = { queue_overflow => residual_void },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_push(queue: usize, value: Val) {
    let size = queue.size;
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = value;
    queue.size = size + 1u32;
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_pop(queue: usize) -> Val {
    let head = queue.front;
    let value = queue.buf[head];
    queue.front = (head + 1u32) & 65535u32;
    queue.size = queue.size - 1u32;
    value
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_swap(queue: usize) {
    let _size = queue.size; // prefix word ahead of `buf`
    let head = queue.front;
    let i1 = (head + 1u32) & 65535u32;
    let a = queue.buf[head];
    let b = queue.buf[i1];
    queue.buf[head] = b;
    queue.buf[i1] = a;
}

#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = { queue_overflow => residual_void },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_dup(queue: usize) {
    let size = queue.size;
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let head = queue.front;
    let front = queue.buf[head];
    let new_head = (head + 65535u32) & 65535u32;
    queue.buf[new_head] = front;
    queue.front = new_head;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_add => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_add(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let sum = (r2 >> 1) + (r1 >> 1);
    let result = if ((r1 & r2) & 1 != 0) & (((sum << 1) >> 1) == sum) {
        val_retag_small(sum)
    } else {
        val_add(r2, r1)
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_add => elidable_int,
    },
    native_int_binops = { val_add => IntAdd },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_add(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_add(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_sub => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_sub(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let diff = (r2 >> 1) - (r1 >> 1);
    let result = if ((r1 & r2) & 1 != 0) & (((diff << 1) >> 1) == diff) {
        val_retag_small(diff)
    } else {
        val_sub(r2, r1)
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_sub => elidable_int,
    },
    native_int_binops = { val_sub => IntSub },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_sub(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_sub(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_mul => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_mul(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let av = r2 >> 1;
    let bv = r1 >> 1;
    let av32 = (av << 32) >> 32;
    let bv32 = (bv << 32) >> 32;
    let prod = av32 * bv32;
    let result =
        if ((r1 & r2) & 1 != 0) & (av32 == av) & (bv32 == bv) & (((prod << 1) >> 1) == prod) {
            val_retag_small(prod)
        } else {
            val_mul(r2, r1)
        };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_mul => elidable_int,
    },
    native_int_binops = { val_mul => IntMul },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_mul(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_mul(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_div => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_div(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_div(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_mod => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_mod(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_mod(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_ge_jit => elidable_int,
    },
    native_tag_small = { val_retag_small },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_cmp(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = if (r1 & r2) & 1 != 0 {
        val_retag_small((r2 >= r1) as i64)
    } else {
        val_ge_jit(r2, r1)
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(not(feature = "bigint-backend"))]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = { queue_overflow => residual_void },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_cmp(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = (r2 >= r1) as i64;
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_add => elidable_int,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_add_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = match r2.checked_add(r1) {
        Some(sum) => sum,
        None => val_add(r2, r1),
    };
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_sub => elidable_int,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_sub_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = match r2.checked_sub(r1) {
        Some(diff) => diff,
        None => val_sub(r2, r1),
    };
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_mul => elidable_int,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_mul_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = match r2.checked_mul(r1) {
        Some(prod) => prod,
        None => val_mul(r2, r1),
    };
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
    },
    native_int_binops = { val_ge_raw => IntGe },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_cmp_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    stack.buf[i2] = val_ge_raw(r2, r1);
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_div => elidable_int,
        val_div_raw => elidable_int_cannot_raise,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_div_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    // Divisor −1 is guarded out wholesale: it is the only divisor for which a
    // quotient can fail to fit the word (`i64::MIN / -1`), and `val_div` leaves
    // mode 0 for that one. Testing the divisor alone keeps the test to a single
    // compare, and the arm the tracer records for it puts the conversion in the
    // interpreter.
    stack.buf[i2] = if (r1 >> 0) == -1 {
        val_div(r2, r1)
    } else {
        val_div_raw(r2, r1)
    };
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = {
        stack: ref(super::linkedlist::Stack),
    },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Stack::buf => i64,
    },
    calls = {
        val_mod_raw => elidable_int_cannot_raise,
    },
    inlined_prefix = {
        super::linkedlist::Stack::base => super::linkedlist::ListBase,
    },
)]
pub fn stack_mod_raw(stack: usize) {
    let size = stack.size;
    let i1 = size - 1u32;
    let i2 = size - 2u32;
    let r1 = stack.buf[i1];
    let r2 = stack.buf[i2];
    // No guard: every remainder fits the word, `i64::MIN % -1` included.
    stack.buf[i2] = val_mod_raw(r2, r1);
    stack.size = i1;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_add => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_add_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = match r2.checked_add(r1) {
        Some(sum) => sum,
        None => val_add(r2, r1),
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_sub => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_sub_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = match r2.checked_sub(r1) {
        Some(diff) => diff,
        None => val_sub(r2, r1),
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_mul => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_mul_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = match r2.checked_mul(r1) {
        Some(prod) => prod,
        None => val_mul(r2, r1),
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_ge_raw => elidable_int,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_cmp_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_ge_raw(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_div => elidable_int,
        val_div_raw => elidable_int_cannot_raise,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_div_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = if (r1 >> 0) == -1 {
        val_div(r2, r1)
    } else {
        val_div_raw(r2, r1)
    };
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(feature = "bigint-backend")]
#[inline(always)]
#[majit_macros::jit_inline(
    trace_cfg = (feature = "jit"),
    ref_params = { queue: ref(super::linkedlist::Queue) },
    int_fields = {
        super::linkedlist::ListBase::size => u32,
        super::linkedlist::Queue::front => u32,
    },
    array_fields = {
        super::linkedlist::ListBase::head => i64,
        super::linkedlist::Queue::buf => i64,
    },
    calls = {
        queue_overflow => residual_void,
        val_mod_raw => elidable_int_cannot_raise,
    },
    inlined_prefix = { super::linkedlist::Queue::base => super::linkedlist::ListBase },
)]
pub fn queue_mod_raw(queue: usize) {
    let head = queue.front;
    let r1 = queue.buf[head];
    let head2 = (head + 1u32) & 65535u32;
    let r2 = queue.buf[head2];
    let size = queue.size - 2u32;
    queue.front = (head2 + 1u32) & 65535u32;
    queue.size = size;
    let result = val_mod_raw(r2, r1);
    if size == 65536u32 {
        queue_overflow(queue);
    }
    let idx = (queue.front + size) & 65535u32;
    queue.buf[idx] = result;
    queue.size = size + 1u32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::linkedlist::Queue;

    #[test]
    fn stack_push_pop_roundtrip() {
        let _lock = crate::storage::nursery_test_lock();
        let mut s = Stack::new();
        let p = &mut s as *mut Stack as usize;
        stack_push(p, val_from_i32(1));
        stack_push(p, val_from_i32(2));
        stack_push(p, val_from_i32(3));
        assert_eq!(val_to_i64(&stack_pop(p)), 3);
        assert_eq!(val_to_i64(&stack_pop(p)), 2);
        assert_eq!(val_to_i64(&stack_pop(p)), 1);
    }

    #[test]
    fn stack_arith_dispatches_through_pointer() {
        let _lock = crate::storage::nursery_test_lock();
        let mut s = Stack::new();
        let p = &mut s as *mut Stack as usize;
        stack_push(p, val_from_i32(7));
        stack_push(p, val_from_i32(3));
        // add: r1=3, r2=7, push r2+r1=10 (replaces top)
        stack_add(p);
        assert_eq!(val_to_i64(&stack_pop(p)), 10);
    }

    #[test]
    fn queue_push_pop_fifo_order() {
        let _lock = crate::storage::nursery_test_lock();
        let mut q = Queue::new();
        let p = &mut q as *mut Queue as usize;
        queue_push(p, val_from_i32(1));
        queue_push(p, val_from_i32(2));
        queue_push(p, val_from_i32(3));
        assert_eq!(val_to_i64(&queue_pop(p)), 1);
        assert_eq!(val_to_i64(&queue_pop(p)), 2);
        assert_eq!(val_to_i64(&queue_pop(p)), 3);
    }

    #[test]
    fn queue_add_pushes_sum_to_back() {
        let _lock = crate::storage::nursery_test_lock();
        let mut q = Queue::new();
        let p = &mut q as *mut Queue as usize;
        queue_push(p, val_from_i32(7));
        queue_push(p, val_from_i32(3));
        // Queue::add pops front twice (r1=7, r2=3), pushes r2+r1=10 to back.
        queue_add(p);
        assert_eq!(val_to_i64(&queue_pop(p)), 10);
    }
}
