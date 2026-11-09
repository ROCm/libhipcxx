//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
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

#ifndef _CUDA_STD___ATOMIC_TYPES_LOCKED_H
#define _CUDA_STD___ATOMIC_TYPES_LOCKED_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__atomic/types/base.h>
#include <cuda/std/__atomic/types/common.h>
#include <cuda/std/__type_traits/remove_cv.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Runs __f with the lock held.
//
// NOTE(HIP/AMD): an AMD wavefront has one program counter for all its lanes, so a lane that leaves a spin loop is
// masked off until every active lane has left it. With a spin loop followed by the unlock, the lane that wins the
// exchange never reaches the unlock while another lane of its wavefront still spins on the same lock, and the
// wavefront hangs. On the device, a lane therefore runs __f and unlocks in the branch where its exchange won, and the
// loop runs until no active lane still needs the lock. The loop condition must stay a ballot: with a per-lane
// condition the compiler turns the loop back into a spin followed by the unlock.
template <typename _Lock, typename _Sco, typename _Fn>
_CCCL_HOST_DEVICE_API void __atomic_locked_run(_Lock* __lock, _Sco, _Fn&& __f) noexcept
{
#if _CCCL_HIP_COMPILATION() && _CCCL_DEVICE_COMPILATION()
  bool __done = false;
  do
  {
    if (!__done
        && 0 == __atomic_exchange_dispatch(__lock, _CCCL_ATOMIC_FLAG_TYPE(true), memory_order_acquire, _Sco{}))
    {
      __f();
      __atomic_store_dispatch(__lock, _CCCL_ATOMIC_FLAG_TYPE(false), memory_order_release, _Sco{});
      __done = true;
    }
  } while (__builtin_amdgcn_ballot_w64(!__done) != 0);
#else // ^^^ HIP device ^^^ / vvv otherwise vvv
  while (1 == __atomic_exchange_dispatch(__lock, _CCCL_ATOMIC_FLAG_TYPE(true), memory_order_acquire, _Sco{}))
    /*spin*/;
  __f();
  __atomic_store_dispatch(__lock, _CCCL_ATOMIC_FLAG_TYPE(false), memory_order_release, _Sco{});
#endif // ^^^ otherwise ^^^
}

// Locked atomics must override the dispatch to be able to implement RMW primitives around the embedded lock.
template <typename _Tp>
struct __atomic_locked_storage
{
  using __underlying_t                = _Tp;
  static constexpr __atomic_tag __tag = __atomic_tag::__atomic_locked_tag;

  _Tp __a_value;
  mutable __atomic_storage<_CCCL_ATOMIC_FLAG_TYPE> __a_lock;

  _CCCL_HIDE_FROM_ABI explicit constexpr __atomic_locked_storage() noexcept = default;

  _CCCL_HOST_DEVICE_API constexpr explicit __atomic_locked_storage(_Tp value) noexcept
      : __a_value(value)
      , __a_lock{}
  {}

  template <typename _Sco, typename _Fn>
  _CCCL_HOST_DEVICE_API void __with_lock(_Sco, _Fn&& __f) const volatile noexcept
  {
    __atomic_locked_run(&__a_lock, _Sco{}, __f);
  }
  template <typename _Sco, typename _Fn>
  _CCCL_HOST_DEVICE_API void __with_lock(_Sco, _Fn&& __f) const noexcept
  {
    __atomic_locked_run(&__a_lock, _Sco{}, __f);
  }
};

template <typename _Sto, typename _Up, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API void __atomic_init_dispatch(_Sto* __a, _Up __val)
{
  __atomic_assign_volatile(&__a->__a_value, __val);
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API void __atomic_store_dispatch(_Sto* __a, _Up __val, memory_order, _Sco = {})
{
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__a->__a_value, __val);
  });
}

template <typename _Sto, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_load_dispatch(const _Sto* __a, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_exchange_dispatch(_Sto* __a, _Up __value, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, __value);
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API bool __atomic_compare_exchange_strong_dispatch(
  _Sto* __a, _Up* __expected, _Up __value, memory_order, memory_order, _Sco = {})
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __temp;
  bool __ret = false;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__temp, __a->__a_value);
    __ret = __temp == *__expected;
    if (__ret)
    {
      __atomic_assign_volatile(&__a->__a_value, __value);
    }
    else
    {
      __atomic_assign_volatile(__expected, __a->__a_value);
    }
  });
  return __ret;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API bool
__atomic_compare_exchange_weak_dispatch(_Sto* __a, _Up* __expected, _Up __value, memory_order, memory_order, _Sco = {})
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __temp;
  bool __ret = false;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__temp, __a->__a_value);
    __ret = __temp == *__expected;
    if (__ret)
    {
      __atomic_assign_volatile(&__a->__a_value, __value);
    }
    else
    {
      __atomic_assign_volatile(__expected, __a->__a_value);
    }
  });
  return __ret;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_add_dispatch(_Sto* __a, _Up __delta, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, _Tp(__old + __delta));
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_sub_dispatch(_Sto* __a, _Up __delta, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, _Tp(__old - __delta));
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_and_dispatch(_Sto* __a, _Up __pattern, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, _Tp(__old & __pattern));
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_or_dispatch(_Sto* __a, _Up __pattern, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, _Tp(__old | __pattern));
  });
  return __old;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_locked<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_xor_dispatch(_Sto* __a, _Up __pattern, memory_order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  _Tp __old;
  __a->__with_lock(_Sco{}, [&] {
    __atomic_assign_volatile(&__old, __a->__a_value);
    __atomic_assign_volatile(&__a->__a_value, _Tp(__old ^ __pattern));
  });
  return __old;
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ATOMIC_TYPES_LOCKED_H
