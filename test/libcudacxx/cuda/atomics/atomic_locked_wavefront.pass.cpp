//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// UNSUPPORTED: libcpp-has-no-threads, pre-sm-70
// UNSUPPORTED: windows

// <cuda/atomic>

// Atomics on types that are not lock-free use an embedded lock. Every thread of the block, so several lanes of one
// wavefront or warp, uses the same locked object at once; a lock that the winning lane cannot release while other
// lanes of its wavefront still spin hangs here.

#include <cuda/atomic>
#include <cuda/std/cassert>

#include "cuda_space_selector.h"
#include "test_macros.h"

struct S16
{
  long long a;
  long long b;
};

TEST_FUNC bool operator==(const S16& x, const S16& y)
{
  return x.a == y.a && x.b == y.b;
}

template <class A>
TEST_DEVICE_FUNC void cas_increment(A& a, bool weak)
{
  S16 e = a.load();
  if (weak)
  {
    while (!a.compare_exchange_weak(e, S16{e.a + 1, e.b - 1}))
    {
    }
  }
  else
  {
    while (!a.compare_exchange_strong(e, S16{e.a + 1, e.b - 1}))
    {
    }
  }
}

template <cuda::thread_scope Sco>
struct two_atomics
{
  TEST_FUNC explicit two_atomics(S16 v)
      : a(v)
      , b(v)
  {}

  cuda::atomic<S16, Sco> a;
  cuda::atomic<S16, Sco> b;
};

template <template <typename, typename> class Selector, cuda::thread_scope Sco>
TEST_DEVICE_FUNC void test()
{
  const long long n  = blockDim.x;
  const long long id = threadIdx.x + 1;

  __shared__ unsigned long long sum;
  cuda::atomic_ref<unsigned long long, cuda::thread_scope_block> sum_ref(sum);

  Selector<two_atomics<Sco>, constructor_initializer> sel;
  two_atomics<Sco>& objs = *sel.construct(S16{0, 0});
  auto& a                = objs.a;
  auto& b                = objs.b;

  // store and load: a load sees one whole stored value
  a.store(S16{id, -id});
  {
    const S16 v = a.load();
    assert(v.a >= 1 && v.a <= n && v.b == -v.a);
  }
  __syncthreads();

  // exchange: the returned values and the final value are 0 and the n stored values
  if (threadIdx.x == 0)
  {
    a.store(S16{0, 0});
    sum = 0;
  }
  __syncthreads();
  {
    const S16 old = a.exchange(S16{id, -id});
    assert(old.b == -old.a);
    sum_ref.fetch_add(static_cast<unsigned long long>(old.a));
  }
  __syncthreads();
  if (threadIdx.x == 0)
  {
    const S16 v = a.load();
    assert(sum + static_cast<unsigned long long>(v.a) == static_cast<unsigned long long>(n * (n + 1) / 2));
  }
  __syncthreads();

  // compare-exchange increments, strong and weak
  for (int weak = 0; weak < 2; ++weak)
  {
    if (threadIdx.x == 0)
    {
      a.store(S16{0, 0});
    }
    __syncthreads();
    cas_increment(a, weak != 0);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(a.load() == (S16{n, -n}));
    }
    __syncthreads();
  }

  // divergent branches: odd lanes lock one object while even lanes lock another
  if (threadIdx.x == 0)
  {
    a.store(S16{0, 0});
    b.store(S16{0, 0});
  }
  __syncthreads();
  if (threadIdx.x & 1)
  {
    cas_increment(a, false);
  }
  else
  {
    cas_increment(b, true);
  }
  __syncthreads();
  if (threadIdx.x == 0)
  {
    assert(a.load() == (S16{n / 2, -(n / 2)}));
    assert(b.load() == (S16{n - n / 2, -(n - n / 2)}));
  }
  __syncthreads();

#if _CCCL_HAS_INT128()
  {
    using I = cuda::atomic<__int128_t, Sco>;
    Selector<I, constructor_initializer> sel_i;
    I& i = *sel_i.construct(__int128_t(0));

    const __int128_t bit = __int128_t(1) << (threadIdx.x % 128);

    i.fetch_add(1);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(i.load() == n);
    }
    __syncthreads();
    i.fetch_sub(1);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(i.load() == 0);
    }
    __syncthreads();
    i.fetch_or(bit);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(i.load() == (n >= 128 ? __int128_t(-1) : (__int128_t(1) << n) - 1));
    }
    __syncthreads();
    i.fetch_and(~bit);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(i.load() == 0);
      i.store(0);
    }
    __syncthreads();
    // with n a multiple of 256, every bit is flipped an even number of times
    i.fetch_xor(bit);
    __syncthreads();
    if (threadIdx.x == 0)
    {
      assert(n % 256 != 0 || i.load() == 0);
    }
    __syncthreads();
  }
#endif // _CCCL_HAS_INT128()
}

int main(int, char**)
{
  NV_DISPATCH_TARGET(
    NV_IS_HOST,
    (cuda_thread_count = 256;),
    NV_IS_DEVICE,
    (test<shared_memory_selector, cuda::thread_scope_block>();
     test<global_memory_selector, cuda::thread_scope_device>();))

  return 0;
}
