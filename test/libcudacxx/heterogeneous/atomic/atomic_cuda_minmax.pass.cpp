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

// XFAIL: enable-tile
// error: asm statement is unsupported in tile code

// UNSUPPORTED: nvrtc, hiprtc, pre-sm-60
// UNSUPPORTED: windows && pre-sm-70

// fetch_max and fetch_min on coherent host memory (hipHostMalloc) and on managed memory, alternating between the host
// and the device. Some targets cannot apply the native max/min instruction to fine-grained host memory, so the
// device must fall back to a compare-and-swap loop there, at device scope as well as at system scope.

#include <cuda/atomic>
#include <cuda/std/cassert>

#include "common.h"

template <cuda::thread_scope Scope>
void validate_scope()
{
  validate_pinned<cuda::atomic<signed char, Scope>, signed_minmax_atomic_testers>();
  validate_pinned<cuda::atomic<short, Scope>, signed_minmax_atomic_testers>();
  validate_pinned<cuda::atomic<int, Scope>, signed_minmax_atomic_testers>();
  validate_pinned<cuda::atomic<long long, Scope>, signed_minmax_atomic_testers>();

  validate_pinned<cuda::atomic<unsigned char, Scope>, minmax_atomic_testers>();
  validate_pinned<cuda::atomic<unsigned short, Scope>, minmax_atomic_testers>();
  validate_pinned<cuda::atomic<unsigned int, Scope>, minmax_atomic_testers>();
  validate_pinned<cuda::atomic<unsigned long long, Scope>, minmax_atomic_testers>();

  validate_pinned<cuda::atomic<float, Scope>, signed_minmax_atomic_testers>();
  validate_pinned<cuda::atomic<double, Scope>, signed_minmax_atomic_testers>();
}

void kernel_invoker()
{
  validate_scope<cuda::thread_scope_system>();
  validate_scope<cuda::thread_scope_device>();
}

int main(int arg, char** argv)
{
  NV_IF_TARGET(NV_IS_HOST, (kernel_invoker();))

  return 0;
}
