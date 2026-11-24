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

// cuda::atomic<T> with an 8- or 16-bit T keeps the value in a 32-bit word. fetch_add and fetch_sub carry and borrow
// into the bits above T; the operations that follow must still act on the T value only.

#include <cuda/atomic>
#include <cuda/std/cassert>
#include <cuda/std/limits>

#include "cuda_space_selector.h"
#include "test_macros.h"

template <class T, template <typename, typename> class Selector>
TEST_FUNC void test()
{
  using A = cuda::atomic<T, cuda::thread_scope_device>;

  // carry out of the top bit, then max
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(-1));
    a.fetch_add(T(1));
    assert(a.load() == T(0));
    assert(a.fetch_max(T(5)) == T(0));
    assert(a.load() == T(5));
  }
  // carry out of the top bit, then min against a larger value
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(-1));
    a.fetch_add(T(1));
    assert(a.fetch_min(T(5)) == T(0));
    assert(a.load() == T(0));
  }
  // overflow of the maximum, then max against 0
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(cuda::std::numeric_limits<T>::max());
    a.fetch_add(T(1));
    const T v = a.load();
    assert(a.fetch_max(T(0)) == v);
    assert(a.load() == (v > T(0) ? v : T(0)));
  }
  // borrow below 0, then max and min
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(0));
    a.fetch_sub(T(1));
    assert(a.load() == T(-1));
    assert(a.fetch_max(T(5)) == T(-1));
    assert(a.load() == (T(-1) > T(5) ? T(-1) : T(5)));
    a.store(T(0));
    a.fetch_sub(T(1));
    assert(a.fetch_min(T(5)) == T(-1));
    assert(a.load() == (T(-1) < T(5) ? T(-1) : T(5)));
  }
  // overflow of the maximum, then compare-exchange against the wrapped value. For a signed T the proxy word keeps the
  // carry in its upper bits, so comparing the whole word never matches and compare_exchange_strong spins forever
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(cuda::std::numeric_limits<T>::max());
    a.fetch_add(T(1));
    T e = cuda::std::numeric_limits<T>::min();
    assert(a.compare_exchange_strong(e, T(3)));
    assert(a.load() == T(3));
  }
  // carry, then compare-exchange against the value
  {
    Selector<A, constructor_initializer> sel;
    A& a = *sel.construct(T(-1));
    a.fetch_add(T(1));
    T e = T(0);
    assert(a.compare_exchange_strong(e, T(7)));
    assert(a.load() == T(7));
    e = T(1);
    assert(!a.compare_exchange_strong(e, T(9)));
    assert(e == T(7));
    a.fetch_add(T(-7));
    a.fetch_add(T(-1));
    a.fetch_add(T(1));
    e = T(0);
    while (!a.compare_exchange_weak(e, T(3)))
    {
      assert(e == T(0));
    }
    assert(a.load() == T(3));
  }
}

template <template <typename, typename> class Selector>
TEST_FUNC void test_all()
{
  test<char, Selector>();
  test<signed char, Selector>();
  test<unsigned char, Selector>();
  test<short, Selector>();
  test<unsigned short, Selector>();
}

int main(int, char**)
{
  NV_DISPATCH_TARGET(NV_IS_HOST,
                     (test_all<local_memory_selector>();),
                     NV_PROVIDES_SM_70,
                     (test_all<local_memory_selector>();))

  NV_IF_TARGET(NV_IS_DEVICE, (test_all<shared_memory_selector>(); test_all<global_memory_selector>();))

  return 0;
}
