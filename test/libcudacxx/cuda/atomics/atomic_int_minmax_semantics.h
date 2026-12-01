// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Integer fetch_max and fetch_min return the previous value and store the larger (smaller) of the previous value and
// the operand, for every width, signedness, scope and memory order, on the host and on the device (global, shared and
// local memory). This covers the library compare-exchange loop and its early exit as well as the native instruction:
// an operand that loses the comparison or is equal leaves the value unchanged, and the extremes of the type compare
// correctly.
//
// The tests are split by width into atomic_int_minmax_semantics_<width>bit.pass.cpp; one file for every type exceeds
// the lit compile timeout when built for several offload architectures.

#ifndef ATOMIC_INT_MINMAX_SEMANTICS_H
#define ATOMIC_INT_MINMAX_SEMANTICS_H

#include <cuda/atomic>
#include <cuda/std/cassert>
#include <cuda/std/limits>

#include "cuda_space_selector.h"
#include "test_macros.h"

template <class T, cuda::thread_scope Scope, template <typename, typename> class Selector>
TEST_FUNC void test_order(cuda::memory_order order)
{
  using A      = cuda::atomic<T, Scope>;
  const T lo   = cuda::std::numeric_limits<T>::min();
  const T hi   = cuda::std::numeric_limits<T>::max();
  const T mid  = T(hi / 2);
  const T mid1 = T(mid + 1);

  // a larger operand replaces the value, a smaller or equal one does not
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(mid);
    assert(a.fetch_max(mid1, order) == mid);
    assert(a.load() == mid1);
    assert(a.fetch_max(mid, order) == mid1);
    assert(a.load() == mid1);
    assert(a.fetch_max(mid1, order) == mid1);
    assert(a.load() == mid1);
  }
  // a smaller operand replaces the value, a larger or equal one does not
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(mid1);
    assert(a.fetch_min(mid, order) == mid1);
    assert(a.load() == mid);
    assert(a.fetch_min(mid1, order) == mid);
    assert(a.load() == mid);
    assert(a.fetch_min(mid, order) == mid);
    assert(a.load() == mid);
  }
  // the extremes of the type
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(lo);
    assert(a.fetch_max(lo, order) == lo);
    assert(a.load() == lo);
    assert(a.fetch_max(hi, order) == lo);
    assert(a.load() == hi);
    assert(a.fetch_max(lo, order) == hi);
    assert(a.load() == hi);
    assert(a.fetch_min(hi, order) == hi);
    assert(a.load() == hi);
    assert(a.fetch_min(lo, order) == hi);
    assert(a.load() == lo);
    assert(a.fetch_min(hi, order) == lo);
    assert(a.load() == lo);
  }
  // signed comparison across zero; for unsigned T, T(-1) is the maximum
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(-1));
    assert(a.fetch_max(T(0), order) == T(-1));
    assert(a.load() == (cuda::std::numeric_limits<T>::is_signed ? T(0) : T(-1)));
  }
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(1));
    assert(a.fetch_min(T(-1), order) == T(1));
    assert(a.load() == (cuda::std::numeric_limits<T>::is_signed ? T(-1) : T(1)));
  }
}

template <class T, cuda::thread_scope Scope, template <typename, typename> class Selector>
TEST_FUNC void test_scope()
{
  test_order<T, Scope, Selector>(cuda::memory_order_relaxed);
  test_order<T, Scope, Selector>(cuda::memory_order_consume);
  test_order<T, Scope, Selector>(cuda::memory_order_acquire);
  test_order<T, Scope, Selector>(cuda::memory_order_release);
  test_order<T, Scope, Selector>(cuda::memory_order_acq_rel);
  test_order<T, Scope, Selector>(cuda::memory_order_seq_cst);
}

template <class T, template <typename, typename> class Selector>
TEST_FUNC void test_type()
{
  test_scope<T, cuda::thread_scope_block, Selector>();
  test_scope<T, cuda::thread_scope_device, Selector>();
  test_scope<T, cuda::thread_scope_system, Selector>();
}

template <class Signed, class Unsigned>
TEST_FUNC void test_types()
{
  NV_IF_ELSE_TARGET(
    NV_IS_HOST,
    (test_type<Signed, local_memory_selector>(); test_type<Unsigned, local_memory_selector>();),
    (test_type<Signed, shared_memory_selector>(); test_type<Unsigned, shared_memory_selector>();
     test_type<Signed, global_memory_selector>();
     test_type<Unsigned, global_memory_selector>();
     test_type<Signed, local_memory_selector>();
     test_type<Unsigned, local_memory_selector>();))
}

#endif // ATOMIC_INT_MINMAX_SEMANTICS_H
