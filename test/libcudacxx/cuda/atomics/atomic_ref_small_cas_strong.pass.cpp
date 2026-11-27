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

// UNSUPPORTED: libcpp-has-no-threads, pre-sm-70
// UNSUPPORTED: windows

// <cuda/atomic>

// compare_exchange_strong on a 1- or 2-byte object must not fail while the object holds the expected value, even
// when other threads change the other bytes of the same 32-bit word at the same time. Each thread owns one element
// and flips it 0 -> 1 -> 0; its neighbours flip the other elements of the word, and nobody else writes it.

#include <cuda/atomic>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include "cuda_space_selector.h"
#include "test_macros.h"

constexpr int thread_count = 256;
constexpr int iterations   = 64;

template <class T>
struct alignas(4) elements
{
  TEST_FUNC elements()
      : v{}
  {}

  T v[thread_count];
};

template <class T, cuda::thread_scope Sco, template <typename, typename> class Selector>
TEST_DEVICE_FUNC void test()
{
  assert(blockDim.x == thread_count);
  Selector<elements<T>, constructor_initializer> sel;
  elements<T>& e = *sel.construct();
  cuda::atomic_ref<T, Sco> mine(e.v[threadIdx.x]);

  for (int i = 0; i < iterations; ++i)
  {
    for (int from = 0; from < 2; ++from)
    {
      T expected      = T(from);
      const bool done = mine.compare_exchange_strong(expected, T(1 - from));
      assert(done);
    }
  }
  __syncthreads();
}

template <class T>
TEST_DEVICE_FUNC void test_scopes()
{
  test<T, cuda::thread_scope_block, shared_memory_selector>();
  test<T, cuda::thread_scope_block, global_memory_selector>();
  test<T, cuda::thread_scope_device, global_memory_selector>();
  test<T, cuda::thread_scope_system, global_memory_selector>();
}

int main(int, char**)
{
  NV_DISPATCH_TARGET(NV_IS_HOST,
                     (cuda_thread_count = 256;),
                     NV_IS_DEVICE,
                     (test_scopes<cuda::std::uint8_t>(); test_scopes<cuda::std::uint16_t>();))

  return 0;
}
