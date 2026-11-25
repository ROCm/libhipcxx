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

// UNSUPPORTED: libcpp-has-no-threads, pre-sm-60
// UNSUPPORTED: windows && pre-sm-70

// <cuda/atomic>

// Floating-point fetch_max and fetch_min treat NaN like fmax / fmin, on the host and on the device (global, shared and
// local memory), whether the target applies the instruction natively or the library emulates it with a
// compare-exchange loop: a NaN operand is ignored, a NaN stored value is replaced, and if both are NaN the result is
// NaN. The sign of zero is not specified, only that -0 and +0 compare equal.

#include <cuda/atomic>
#include <cuda/std/cassert>
#include <cuda/std/limits>

#include "cuda_space_selector.h"
#include "test_macros.h"

template <class T, cuda::thread_scope Scope, template <typename, typename> class Selector>
TEST_FUNC void test_order(cuda::memory_order order)
{
  using A          = cuda::atomic<T, Scope>;
  const T nan      = cuda::std::numeric_limits<T>::quiet_NaN();
  const T neg_zero = -T(0);
  const T pos_zero = T(0);

  // +0 and -0 compare equal: the stored value is still a zero afterwards
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(neg_zero);
    assert(a.fetch_max(pos_zero, order) == T(0));
    assert(a.load() == T(0));
    assert(a.fetch_min(neg_zero, order) == T(0));
    assert(a.load() == T(0));
  }
  // a NaN stored value is replaced
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(nan);
    const T old = a.fetch_max(T(1), order);
    assert(old != old);
    assert(a.load() == T(1));
  }
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(nan);
    const T old = a.fetch_min(T(1), order);
    assert(old != old);
    assert(a.load() == T(1));
  }
  // both NaN: the result is NaN
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(nan);
    const T old = a.fetch_max(nan, order);
    const T now = a.load();
    assert(old != old);
    assert(now != now);
  }
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(nan);
    const T old = a.fetch_min(nan, order);
    const T now = a.load();
    assert(old != old);
    assert(now != now);
  }
  // a NaN operand is ignored
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(1));
    assert(a.fetch_max(nan, order) == T(1));
    assert(a.load() == T(1));
  }
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(1));
    assert(a.fetch_min(nan, order) == T(1));
    assert(a.load() == T(1));
  }
  // ordinary values
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(2));
    assert(a.fetch_max(T(3), order) == T(2));
    assert(a.fetch_max(T(1), order) == T(3));
    assert(a.load() == T(3));
    assert(a.fetch_min(T(1), order) == T(3));
    assert(a.fetch_min(T(5), order) == T(1));
    assert(a.load() == T(1));
  }
}

template <class T, cuda::thread_scope Scope, template <typename, typename> class Selector>
TEST_FUNC void test_scope()
{
  test_order<T, Scope, Selector>(cuda::memory_order_relaxed);
  test_order<T, Scope, Selector>(cuda::memory_order_acquire);
  test_order<T, Scope, Selector>(cuda::memory_order_release);
  test_order<T, Scope, Selector>(cuda::memory_order_seq_cst);
}

template <template <typename, typename> class Selector>
TEST_FUNC void test_all()
{
  test_scope<float, cuda::thread_scope_block, Selector>();
  test_scope<float, cuda::thread_scope_device, Selector>();
  test_scope<float, cuda::thread_scope_system, Selector>();
  test_scope<double, cuda::thread_scope_block, Selector>();
  test_scope<double, cuda::thread_scope_device, Selector>();
  test_scope<double, cuda::thread_scope_system, Selector>();
}

int main(int, char**)
{
  // The same expectations hold on the host and on the device.
  NV_IF_ELSE_TARGET(
    NV_IS_HOST,
    (test_all<local_memory_selector>();),
    (test_all<shared_memory_selector>(); test_all<global_memory_selector>(); test_all<local_memory_selector>();))

  return 0;
}
