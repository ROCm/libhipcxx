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

// On the device, floating-point fetch_max and fetch_min follow the hardware fmax / fmin instructions, whether the
// target applies them natively or the library emulates them with a compare-exchange loop: a NaN operand is ignored,
// a NaN stored value is replaced, and -0 orders below +0.

#include <cuda/atomic>
#include <cuda/std/cassert>
#include <cuda/std/limits>

#include "cuda_space_selector.h"
#include "test_macros.h"

template <class T>
TEST_FUNC bool is_negative_zero(T v)
{
  return v == T(0) && __builtin_signbit(v);
}

template <class T>
TEST_FUNC bool is_positive_zero(T v)
{
  return v == T(0) && !__builtin_signbit(v);
}

template <class T, cuda::thread_scope Scope, template <typename, typename> class Selector>
TEST_FUNC void test_order(cuda::memory_order order)
{
  using A            = cuda::atomic<T, Scope>;
  const T nan        = cuda::std::numeric_limits<T>::quiet_NaN();
  const T neg_zero   = -T(0);
  const T pos_zero   = T(0);

  // fetch_max: +0 replaces a stored -0
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(neg_zero);
    assert(is_negative_zero(a.fetch_max(pos_zero, order)));
    assert(is_positive_zero(a.load()));
  }
  // fetch_max: -0 does not replace a stored +0
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(pos_zero);
    assert(is_positive_zero(a.fetch_max(neg_zero, order)));
    assert(is_positive_zero(a.load()));
  }
  // fetch_min: -0 replaces a stored +0
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(pos_zero);
    assert(is_positive_zero(a.fetch_min(neg_zero, order)));
    assert(is_negative_zero(a.load()));
  }
  // fetch_min: +0 does not replace a stored -0
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(neg_zero);
    assert(is_negative_zero(a.fetch_min(pos_zero, order)));
    assert(is_negative_zero(a.load()));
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
  // Device only: the host implementation of fetch_max / fetch_min is a plain compare-exchange loop that does not
  // distinguish -0 from +0.
  NV_IF_TARGET(NV_IS_DEVICE, (test_all<shared_memory_selector>(); test_all<global_memory_selector>();))

  return 0;
}
