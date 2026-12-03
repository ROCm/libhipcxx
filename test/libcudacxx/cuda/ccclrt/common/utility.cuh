//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// MIT License
//
// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef __COMMON_UTILITY_H__
#define __COMMON_UTILITY_H__

// NOTE(HIP/AMD): the upstream-named <cuda_runtime_api.h> does not
// exist on a HIP-only system; the test uses the hip* runtime API from the
// force-included <hip/hip_runtime.h>, so this include is unnecessary on HIP. Gate on
// __HIP_PLATFORM_AMD__ rather than _CCCL_HIP_COMPILATION() because
// the latter is only defined after some <cuda/std/...> headers have
// established it -- the clang-hip preprocessor sets the former
// unconditionally.
#if !defined(__HIP_PLATFORM_AMD__)
#  include <cuda_runtime_api.h>
// cuda_runtime_api needs to come first
#endif // !__HIP_PLATFORM_AMD__

#include <cuda/__device/device_ref.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/__stream/stream_ref.h>
#include <cuda/atomic>
#include <cuda/std/utility>

#include <new> // IWYU pragma: keep (needed for placement new)
#include <string>
#include <vector>

#include "test_macros.h"

TEST_DEVICE_FUNC inline void ccclrt_require_impl(
  bool condition, const char* condition_text, const char* filename, unsigned int linenum, const char* funcname)
{
  if (!condition)
  {
    // TODO do warp aggregate prints for easier readability?
    printf("%s:%u: %s: block: [%d,%d,%d], thread: [%d,%d,%d] Condition `%s` failed.\n",
           filename,
           linenum,
           funcname,
           blockIdx.x,
           blockIdx.y,
           blockIdx.z,
           threadIdx.x,
           threadIdx.y,
           threadIdx.z,
           condition_text);
    // NOTE(HIP/AMD): on CUDA '__trap()' is a free function intrinsic;
    // on HIP/AMDGCN there is no '__trap' free function but
    // '__builtin_trap()' compiles down to the equivalent s_trap
    // instruction (clang-hip mode).
#if defined(__HIP_PLATFORM_AMD__)
    __builtin_trap();
#else // ^^^ __HIP_PLATFORM_AMD__ ^^^ / vvv !__HIP_PLATFORM_AMD__ vvv
    __trap();
#endif // !__HIP_PLATFORM_AMD__
  }
}

namespace
{
namespace test
{
template <typename T1, typename T2>
T1& assign(T1& t1, T2&& t2)
{
  t1 = ::cuda::std::forward<T2>(t2);
  return t1;
}

struct _malloc_pinned
{
private:
  void* pv = nullptr;

public:
  explicit _malloc_pinned(std::size_t size)
  {
    cuda::__ensure_current_context guard(cuda::device_ref{0});
    _CCCL_TRY_CUDA_API(::hipHostMalloc, "failed to allocate pinned memory", &pv, size);
  }

  ~_malloc_pinned()
  {
    cuda::__ensure_current_context guard(cuda::device_ref{0});
    [[maybe_unused]] auto status = ::hipHostFree(pv);
  }

  template <class T>
  T* get_as() const noexcept
  {
    return static_cast<T*>(pv);
  }
};

template <class T>
struct pinned
{
private:
  _malloc_pinned _mem;

public:
  explicit pinned(T t)
      : _mem(sizeof(T))
  {
    ::new (_mem.get_as<void>()) T(std::move(t));
  }

  ~pinned()
  {
    get()->~T();
  }

  T* get() noexcept
  {
    return _mem.get_as<T>();
  }
  const T* get() const noexcept
  {
    return _mem.get_as<T>();
  }

  T& operator*() noexcept
  {
    return *get();
  }
  const T& operator*() const noexcept
  {
    return *get();
  }
};

template <int N>
struct assign_n
{
  TEST_DEVICE_FUNC constexpr void operator()(int* pi) const noexcept
  {
    *pi = N;
  }
};

template <int N>
struct verify_n
{
  TEST_DEVICE_FUNC void operator()(int* pi) const noexcept
  {
    // TODO: fix clang CUDA require macro
    // CCCLRT_REQUIRE(*pi == N);
    ccclrt_require_impl(*pi == N, "*pi == N", __FILE__, __LINE__, __PRETTY_FUNCTION__);
  }
};

using assign_42 = assign_n<42>;
using verify_42 = verify_n<42>;

struct atomic_add_one
{
  TEST_DEVICE_FUNC void operator()(int* pi) const noexcept
  {
    cuda::atomic_ref atomic_pi(*pi);
    atomic_pi.fetch_add(1);
  }
};

struct atomic_sub_one
{
  TEST_DEVICE_FUNC void operator()(int* pi) const noexcept
  {
    cuda::atomic_ref atomic_pi(*pi);
    atomic_pi.fetch_sub(1);
  }
};

struct spin_until_80
{
  TEST_DEVICE_FUNC void operator()(int* pi) const noexcept
  {
    cuda::atomic_ref atomic_pi(*pi);
    while (atomic_pi.load() != 80)
      ;
  }
};

struct empty_kernel
{
  TEST_DEVICE_FUNC void operator()() const noexcept {}
};

template <class Fn, class... Args>
static __global__ void kernel_launcher(Fn fn, Args... args)
{
  fn(args...);
}

template <class Fn, class... Args>
void launch_kernel_single_thread(cuda::stream_ref stream, Fn fn, Args... args)
{
  cuda::__ensure_current_context guard(stream);
  kernel_launcher<<<1, 1, 0, stream.get()>>>(fn, args...);
  assert(hipGetLastError() == hipSuccess);
}
// Peers of 'dev' that can run the kernels of this test binary.
//
// cuda::device_ref::peers() reports every device that has peer *memory* access
// to 'dev', whatever its architecture. A test that launches a kernel on a
// stream of a peer needs a device the binary has code for. On a node with an
// iGPU next to the GPU under test (e.g. a gfx1036 Ryzen iGPU next to an
// MI300X, gfx942) a launch on the iGPU stream fails in hipGetFuncBySymbol with
// hipErrorInvalidDeviceFunction (98): the binary holds no code object for it.
//
// On HIP this keeps the peers with the same base architecture as 'dev' (the
// gcnArchName without target features such as ":sramecc+:xnack-"). Elsewhere
// all peers are returned.
inline std::vector<cuda::device_ref> peers_compatible_for_kernel_launch(cuda::device_ref dev)
{
  const auto peers = dev.peers();
  std::vector<cuda::device_ref> result;
#if defined(__HIP_PLATFORM_AMD__)
  auto base_arch = [](cuda::device_ref d) {
    hipDeviceProp_t prop{};
    _CCCL_TRY_CUDA_API(::hipGetDeviceProperties, "failed to query device properties", &prop, d.get());
    std::string arch{prop.gcnArchName};
    return arch.substr(0, arch.find(':'));
  };
  const auto dev_arch = base_arch(dev);
  for (auto peer : peers)
  {
    if (base_arch(peer) == dev_arch)
    {
      result.push_back(peer);
    }
  }
#else // ^^^ __HIP_PLATFORM_AMD__ ^^^ / vvv !__HIP_PLATFORM_AMD__ vvv
  result.assign(peers.begin(), peers.end());
#endif // !__HIP_PLATFORM_AMD__
  return result;
}
} // namespace test
} // namespace
#endif // __COMMON_UTILITY_H__
