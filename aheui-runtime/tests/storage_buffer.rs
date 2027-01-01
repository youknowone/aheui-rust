//! The interpreter, inline helpers and bigint root walker share one array layout.
use aheui_runtime::storage::linkedlist::{LinkedList, QUEUE_CAP, Queue, STACK_CAP, Stack};
use aheui_runtime::storage::linkedlist_jit::{queue_dup, queue_pop, stack_pop, stack_push};
use aheui_runtime::value::{val_from_i32, val_to_i64};

#[test]
fn queue_dup_wraps_across_the_header_and_visits_only_live_words() {
    let mut q = Queue::new();
    q.push(val_from_i32(-17));
    queue_dup(&mut q as *mut Queue as usize);
    assert_eq!(q.front, QUEUE_CAP - 1);
    assert_eq!(unsafe { (*q.buf).capacity }, QUEUE_CAP as usize);
    let mut seen = 0;
    q.walk_values_mut(&mut |slot| {
        assert_eq!(val_to_i64(slot), -17);
        seen += 1;
        *slot = val_from_i32(seen);
    });
    assert_eq!(seen, 2);
    assert_eq!(val_to_i64(&queue_pop(&mut q as *mut Queue as usize)), 1);
    assert_eq!(val_to_i64(&q.pop()), 2);
    assert_eq!(q.front, 1);
}

#[test]
fn stack_lazy_allocation_and_last_slot_match_the_interpreter() {
    let mut s = Stack::new();
    assert!(s.buf.is_null());
    stack_push(&mut s as *mut Stack as usize, val_from_i32(-1));
    assert_eq!(unsafe { (*s.buf).capacity }, STACK_CAP as usize);
    for i in 1..STACK_CAP {
        s.push(val_from_i32(i as i32));
    }
    assert_eq!(
        val_to_i64(&stack_pop(&mut s as *mut Stack as usize)),
        i64::from(STACK_CAP - 1)
    );
    assert_eq!(val_to_i64(&s.iter_values().next().unwrap()), -1);
}
