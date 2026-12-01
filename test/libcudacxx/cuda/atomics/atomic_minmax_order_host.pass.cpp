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

// REQUIRES: linux
// UNSUPPORTED: nvrtc, hiprtc

// <cuda/atomic>

// On the host, fetch_max and fetch_min are read-modify-writes even when the operand does not change the value: with
// release, acq_rel or seq_cst they must write (back) the value, so that they take part in the modification order
// with the requested order. relaxed, consume and acquire may return after a load. The atomic sits on a read-only
// page, so a call that writes dies with SIGSEGV, and one that only loads returns. Each call runs in a forked child.

#include <cuda/atomic>
#include <cuda/std/cassert>

#include <new>

#include "test_macros.h"
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

enum class outcome
{
  returned,
  faulted,
  other
};

template <class T, class Fn>
outcome run_in_child(Fn fn)
{
  const long page = sysconf(_SC_PAGESIZE);
  void* mem       = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  assert(mem != MAP_FAILED);
  T* value              = new (mem) T(T(5));
  const int protect_ret = mprotect(mem, page, PROT_READ);
  assert(protect_ret == 0);

  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0)
  {
    // The expected SIGSEGV must not leave a core file behind.
    const rlimit no_core{0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value);
    fn(ref);
    _exit(0);
  }
  int status             = 0;
  const pid_t waited_pid = waitpid(pid, &status, 0);
  assert(waited_pid == pid);
  const int unmap_ret = munmap(mem, page);
  assert(unmap_ret == 0);

  if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
  {
    return outcome::returned;
  }
  if (WIFSIGNALED(status) && (WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS))
  {
    return outcome::faulted;
  }
  return outcome::other;
}

template <class T>
void test_order(cuda::memory_order order, bool must_write)
{
  const outcome expected = must_write ? outcome::faulted : outcome::returned;
  // the stored value is 5: neither operand changes it
  assert(run_in_child<T>([order](cuda::atomic_ref<T, cuda::thread_scope_system>& ref) {
           (void) ref.fetch_max(T(0), order);
         })
         == expected);
  assert(run_in_child<T>([order](cuda::atomic_ref<T, cuda::thread_scope_system>& ref) {
           (void) ref.fetch_min(T(100), order);
         })
         == expected);
}

template <class T>
void test_type()
{
  test_order<T>(cuda::memory_order_relaxed, false);
  test_order<T>(cuda::memory_order_consume, false);
  test_order<T>(cuda::memory_order_acquire, false);
  test_order<T>(cuda::memory_order_release, true);
  test_order<T>(cuda::memory_order_acq_rel, true);
  test_order<T>(cuda::memory_order_seq_cst, true);
}

void test_host()
{
  test_type<signed char>();
  test_type<unsigned short>();
  test_type<int>();
  test_type<unsigned int>();
  test_type<long long>();
  test_type<unsigned long long>();
  test_type<float>();
  test_type<double>();
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test_host();))

  return 0;
}
