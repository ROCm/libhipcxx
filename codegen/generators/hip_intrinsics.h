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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef HIP_INTRINSICS_H
#define HIP_INTRINSICS_H

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>

// =============================================================================
// HIP-side __atomic_*_cuda emitter.
//
// Emits the ENTIRE 'atomic_hip_generated.h' header (header + scope blocks +
// footer) when 'codegen --hip <out>' is invoked. Three scope blocks
// ('block' / 'device' / 'system') are emitted by FormatHipScope; the
// HIP-unsupported 'cluster' scope is emitted by FormatHipScopeUnsupported
// as signature-matching static_asserts that fire at instantiation rather
// than silently mapping to AGENT / WORKGROUP. See the per-call comments
// in FormatHip() for the per-scope routing.
// =============================================================================

// Read the license text pointed to by LICENSE_FILE (set by the codegen build
// target -- see codegen/CMakeLists.txt) and stream it to 'out'. Keeping the
// license text out-of-source (as a sibling .txt) ensures hip_intrinsics.h
// carries at most one license header (its own, at the top of this file) and
// license-verification tools don't see two blocks that they'd flag as
// inconsistent. Aborts on missing / unreadable LICENSE_FILE so a
// misconfigured build fails loudly instead of silently shipping a
// license-less generated header.
inline void FormatHipEmitLicense(std::ostream& out)
{
  const char* license_file = std::getenv("LICENSE_FILE");
  if (license_file == nullptr || *license_file == '\0')
  {
    fmt::print(stderr,
               "FormatHipHeader: LICENSE_FILE env var must be set to the path of\n"
               "  codegen/generators/atomic_hip_generated.license.txt (or equivalent).\n"
               "  Set via 'cmake -E env LICENSE_FILE=... codegen --hip ...' (already\n"
               "  wired in codegen/CMakeLists.txt's libcudacxx.atomics.codegen.hip target).\n");
    std::exit(2);
  }
  std::ifstream license_stream(license_file);
  if (!license_stream.is_open())
  {
    fmt::print(stderr, "FormatHipHeader: cannot open LICENSE_FILE='{}' for reading\n", license_file);
    std::exit(2);
  }
  out << license_stream.rdbuf();
}

// =============================================================================
// fetch_max / fetch_min lowering table.
//
// Inside [[clang::atomic(fine_grained_memory, remote_memory)]] the backend
// emits, per target and scope, either the native max/min instruction or a
// compare-and-swap (CAS) loop. The backend's loop issues a cmpswap every
// iteration, even when the stored value already satisfies the operation, so
// the generated fetch_max/fetch_min use a library CAS loop that only exchanges
// when the value changes, where the backend would emit a CAS loop anyway. No
// macro or builtin exposes that backend decision, so it is probed from the ISA
// by codegen/probe_hip_atomic_lowering.py and kept in
// codegen/generators/hip_atomic_lowering.txt (path in the
// HIP_ATOMIC_LOWERING_FILE env var, set by codegen/CMakeLists.txt).
// =============================================================================

struct HipLoweringRow
{
  std::string arch;
  // key: "<class>:<scope>", value: true if the backend emits a CAS loop.
  std::map<std::string, bool> cas;
};

// Type classes and scopes, in the order used by the table file. Keep in sync
// with TYPE_CLASSES / SCOPES in codegen/probe_hip_atomic_lowering.py.
inline constexpr std::array<const char*, 4> kHipLoweringClasses = {"i32", "i64", "f32", "f64"};
inline constexpr std::array<const char*, 3> kHipLoweringScopes  = {"block", "device", "system"};

inline std::vector<HipLoweringRow> HipReadLoweringTable()
{
  const char* path = std::getenv("HIP_ATOMIC_LOWERING_FILE");
  if (path == nullptr || *path == '\0')
  {
    fmt::print(stderr,
               "FormatHipLoweringTable: HIP_ATOMIC_LOWERING_FILE env var must be set to the path of\n"
               "  codegen/generators/hip_atomic_lowering.txt (already wired in codegen/CMakeLists.txt's\n"
               "  libcudacxx.atomics.codegen.hip target).\n");
    std::exit(2);
  }
  std::ifstream in(path);
  if (!in.is_open())
  {
    fmt::print(stderr, "FormatHipLoweringTable: cannot open HIP_ATOMIC_LOWERING_FILE='{}'\n", path);
    std::exit(2);
  }
  std::vector<HipLoweringRow> rows;
  std::string line;
  while (std::getline(in, line))
  {
    if (auto hash = line.find('#'); hash != std::string::npos)
    {
      line.resize(hash);
    }
    std::istringstream fields(line);
    HipLoweringRow row;
    if (!(fields >> row.arch))
    {
      continue;
    }
    std::string column;
    while (fields >> column)
    {
      // "<class>:<block>,<device>,<system>"
      const auto colon = column.find(':');
      if (colon == std::string::npos)
      {
        fmt::print(stderr, "FormatHipLoweringTable: malformed column '{}' for {}\n", column, row.arch);
        std::exit(2);
      }
      const std::string cls = column.substr(0, colon);
      std::istringstream values(column.substr(colon + 1));
      std::string value;
      for (const char* scope : kHipLoweringScopes)
      {
        if (!std::getline(values, value, ',') || (value != "cas" && value != "native"))
        {
          fmt::print(stderr, "FormatHipLoweringTable: bad value in '{}' for {}\n", column, row.arch);
          std::exit(2);
        }
        row.cas[cls + ":" + scope] = (value == "cas");
      }
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

inline void FormatHipLoweringTable(std::ostream& out)
{
  const auto rows = HipReadLoweringTable();

  // Pack a row into a bit mask: bit (class_index * 3 + scope_index) is set if
  // the backend emits a CAS loop for that class and scope.
  const auto mask_of = [](const HipLoweringRow& row) {
    unsigned mask = 0;
    for (std::size_t c = 0; c < kHipLoweringClasses.size(); ++c)
    {
      for (std::size_t s = 0; s < kHipLoweringScopes.size(); ++s)
      {
        if (row.cas.at(std::string(kHipLoweringClasses[c]) + ":" + kHipLoweringScopes[s]))
        {
          mask |= 1u << (c * kHipLoweringScopes.size() + s);
        }
      }
    }
    return mask;
  };

  // Group the targets with the same mask so that the header stays a handful
  // of #if branches instead of one per target. Targets that never use a CAS
  // loop (mask 0) need no branch: they take the #else.
  std::map<unsigned, std::vector<std::string>> groups;
  for (const auto& row : rows)
  {
    if (const unsigned mask = mask_of(row); mask != 0)
    {
      groups[mask].push_back(row.arch);
    }
  }

  fmt::print(out, R"XXX(
// NOTE(HIP/AMD): how the backend lowers fetch_max / fetch_min above, per target,
// type and scope: a set bit means it emits a compare-and-swap loop (the library
// loop replaces it), a clear bit the native instruction. Bit (class * 3 + scope), classes i32, i64, f32, f64
// and scopes block, device, system. Targets that are not listed get 0 (the
// native builtin is used). Generated from codegen/generators/hip_atomic_lowering.txt,
// which codegen/probe_hip_atomic_lowering.py derives from the compiler's ISA.
)XXX");

  bool first = true;
  for (const auto& [mask, archs] : groups)
  {
    std::string condition;
    std::string summary;
    for (const auto& arch : archs)
    {
      condition += condition.empty() ? "defined(__" : " || \\\n    defined(__";
      condition += arch + "__)";
      summary += (summary.empty() ? "" : ", ") + arch;
    }
    std::string detail;
    for (std::size_t c = 0; c < kHipLoweringClasses.size(); ++c)
    {
      std::string scopes;
      for (std::size_t s = 0; s < kHipLoweringScopes.size(); ++s)
      {
        if (mask & (1u << (c * kHipLoweringScopes.size() + s)))
        {
          scopes += std::string(scopes.empty() ? "" : "/") + kHipLoweringScopes[s];
        }
      }
      detail += fmt::format("{}{}:{}", detail.empty() ? "" : " ", kHipLoweringClasses[c], scopes.empty() ? "-" : scopes);
    }
    fmt::print(out, "// CAS loop for {}\n// on: {}\n", detail, summary);
    fmt::print(out, "#{} {}\n#  define _LIBCUDACXX_HIP_MINMAX_CAS_MASK 0x{:03x}\n", first ? "if" : "elif", condition, mask);
    first = false;
  }
  if (first)
  {
    fmt::print(out, "#define _LIBCUDACXX_HIP_MINMAX_CAS_MASK 0\n");
  }
  else
  {
    fmt::print(out, "#else\n#  define _LIBCUDACXX_HIP_MINMAX_CAS_MASK 0\n#endif\n");
  }

  // One variable template per scope, selecting the mask bit for _Type. 8- and
  // 16-bit types never reach the native builtin (types/small.h widens them to
  // a 32-bit proxy word), so only the 32- and 64-bit classes exist.
  for (std::size_t s = 0; s < kHipLoweringScopes.size(); ++s)
  {
    fmt::print(out, R"XXX(
template <class _Type>
inline constexpr bool __atomic_hip_minmax_cas_{scope}_v =
  (_LIBCUDACXX_HIP_MINMAX_CAS_MASK
   >> ((::cuda::std::is_floating_point<_Type>::value ? (sizeof(_Type) == 8 ? 3 : 2) : (sizeof(_Type) == 8 ? 1 : 0)) * 3 + {index}))
  & 1;
)XXX",
               fmt::arg("scope", kHipLoweringScopes[s]),
               fmt::arg("index", s));
  }
}

inline void FormatHipHeader(std::ostream& out)
{
  FormatHipEmitLicense(out);
  // Embed the path of THIS generator file into the autogen banner via
  // std::filesystem so the comment stays accurate if the file ever moves.
  // __FILE__ is an absolute path at build time; relativise against
  // 'libhipcxx' (the project root marker) for a stable in-tree path.
  std::filesystem::path generator_path = std::filesystem::path(__FILE__).lexically_normal();
  std::string generator_rel            = generator_path.string();
  if (auto pos = generator_rel.find("/codegen/"); pos != std::string::npos)
  {
    generator_rel = generator_rel.substr(pos + 1);
  }
  fmt::print(out, R"XXX(
// This is an autogenerated file. Edits will be lost on the next regeneration --
// modify {0} instead and run
//   cmake --build <build> --target libcudacxx.atomics.codegen.hip.install
// The fetch_max / fetch_min CAS-loop table comes from generators/hip_atomic_lowering.txt;
// to re-probe the compiler for new targets or a new ROCm release and regenerate, run
//   cmake --build <build> --target libcudacxx.atomics.codegen.hip.update
// 'libcudacxx.test.atomics.codegen.hip.diff' guards against in-tree drift.
// clang-format off

#pragma once

#include <hip/hip_runtime.h>

#include <cuda/std/__type_traits/always_false.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/is_unsigned.h>

#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__atomic/functions/cuda_local.h>

#include <cuda/std/__cccl/prologue.h>

// NOTE(HIP/AMD): newer amd-llvm deprecates the __hip_atomic_* builtins used
// below (-Whip-deprecated-builtins), which fails builds that see this header
// as a non-system header under -Werror.
_CCCL_DIAG_PUSH
#if defined(__has_warning)
#  if __has_warning("-Whip-deprecated-builtins")
_CCCL_DIAG_SUPPRESS_CLANG("-Whip-deprecated-builtins")
#  endif
#endif

// NOTE(HIP/AMD): clang assumes by default that an atomic never accesses
// fine-grained or remote memory, and emits the native read-modify-write
// instruction. Some targets cannot apply that instruction to fine-grained
// host memory: over PCIe it is a NOP that returns 0 (MI200 max/min/bitwise
// and FP64), or it only has device scope (MI300 and MI350 at system scope).
// The attribute lifts the assumption for the statement it is on, so the
// backend emits a compare-and-swap loop wherever the target and scope need
// one, and keeps the native instruction elsewhere. It must be on the
// statement holding the builtin; it does not reach callees.
#define _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED [[clang::atomic(fine_grained_memory, remote_memory)]]
)XXX",
             generator_rel);
  FormatHipLoweringTable(out);
  out << R"XXX(
_CCCL_BEGIN_NAMESPACE_CUDA_STD

// NOTE(HIP/AMD): whether storing __val changes __cur under fetch_max / fetch_min,
// for the library CAS loops below. Integers: __cur < __val (max), __val < __cur
// (min). Floating point follows the native fmax / fmin instruction: a NaN
// operand is ignored, a NaN stored value is replaced, and -0 orders below +0,
// so +0 replaces a stored -0 for max and -0 replaces a stored +0 for min. Equal
// values of the same sign are left alone, so the loop does not write them back.
template <class _Type>
static inline _CCCL_DEVICE bool __atomic_hip_fetch_max_changes(_Type __cur, _Type __val) {
    if constexpr (::cuda::std::is_floating_point<_Type>::value) {
        return __val == __val
            && (__cur < __val || !(__cur == __cur)
                || (__cur == __val && __builtin_signbit(__cur) && !__builtin_signbit(__val)));
    } else {
        return __cur < __val;
    }
}

template <class _Type>
static inline _CCCL_DEVICE bool __atomic_hip_fetch_min_changes(_Type __cur, _Type __val) {
    if constexpr (::cuda::std::is_floating_point<_Type>::value) {
        return __val == __val
            && (__val < __cur || !(__cur == __cur)
                || (__cur == __val && !__builtin_signbit(__cur) && __builtin_signbit(__val)));
    } else {
        return __val < __cur;
    }
}
)XXX";
}

inline void FormatHipFooter(std::ostream& out)
{
  out << R"XXX(
_CCCL_END_NAMESPACE_CUDA_STD

_CCCL_DIAG_POP

#include <cuda/std/__cccl/epilogue.h>
)XXX";
}

// Helper for the compare_exchange body: 'system' scope distinguishes weak vs
// strong CAS via the named '__is_weak' parameter; 'block' / 'device' always
// emit weak CAS (anonymous bool param). Returning the body fragment as a
// string lets the compare_exchange template be ONE fmt::format call across
// both shapes (per g26 review on PR #217). Mirrors the upstream reviewer's
// suggested 'checkWeak()' helper verbatim.
inline std::string FormatHipCheckWeak(const std::string& scope_macro, bool cas_branches_on_weak)
{
  if (cas_branches_on_weak)
  {
    return fmt::format(R"XXX(if(__is_weak)
            return __hip_atomic_compare_exchange_weak(__ptr, __expected, __desired, __success_memorder, __failure_memorder, {0});
        else
            return __hip_atomic_compare_exchange_strong(__ptr, __expected, __desired, __success_memorder, __failure_memorder, {0});)XXX",
                       scope_macro);
  }
  return fmt::format(
    "return __hip_atomic_compare_exchange_weak(__ptr, __expected, __desired, __success_memorder, __failure_memorder, "
    "{0});",
    scope_macro);
}

inline void FormatHipScope(std::ostream& out,
                           const std::string& scope_key,
                           const std::string& scope_tag,
                           const std::string& fence_func,
                           const std::string& scope_macro,
                           bool has_ptr_fetch_sub,
                           bool cas_branches_on_weak)
{
  // CAS signature differs by scope: 'system' takes a named '__is_weak' bool;
  // 'block' / 'device' take an anonymous bool (always-weak CAS). The static
  // assertion message also differs ('compare_exchange_*' vs
  // 'compare_exchange_weak') so it stays accurate in either shape.
  const std::string cas_param       = cas_branches_on_weak ? "bool __is_weak" : "bool";
  const std::string cas_assert_kind = cas_branches_on_weak ? "*" : "weak";
  const std::string cas_body        = FormatHipCheckWeak(scope_macro, cas_branches_on_weak);

  // The 6 same-shape fetch ops (and/or/xor/add/max/min) are programmatically
  // assembled as a single chunk so the giant fmt::format below substitutes
  // them via one {fetch_ops_body} placeholder instead of N separate fmt
  // calls (g25 / g27 review).
  std::string fetch_ops_body;
  for (const char* op : {"and", "or", "xor", "add", "max", "min"})
  {
    // NOTE(HIP/AMD): the native builtin is used for every target and type.
    // _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED lets the backend emit a
    // compare-and-swap loop where the target cannot apply the native
    // instruction to fine-grained host memory (for example and/or/xor/max/min
    // and floating-point add on gfx90a, or system scope on gfx942).
    //
    // fetch_max / fetch_min use a library compare-and-swap loop where the
    // backend would emit a CAS loop itself (__atomic_hip_minmax_cas_<scope>_v,
    // from the lowering table above). The backend's loop issues a cmpswap on
    // every iteration, even when the stored value already satisfies the
    // operation, which is up to ~50x slower than a load when many threads hit
    // one address. This loop only exchanges when the value changes, and stops
    // as soon as another thread has made the stored value sufficient. The CAS
    // is the native compare-exchange, so it is correct on fine-grained memory
    // on every target. relaxed, consume and acquire may return after the
    // load, which uses the requested order. release, acq_rel and seq_cst
    // always end in a successful CAS (writing the value back if it does not
    // change): a load can neither release nor join the modification order.
    // Only that CAS returns, so its failure order is relaxed. Floating point
    // follows the native fmax / fmin instruction (see
    // __atomic_hip_fetch_max_changes). Native targets keep the single atomic
    // below.
    std::string cas_loop;
    if (std::string_view(op) == "max" || std::string_view(op) == "min")
    {
      cas_loop = fmt::format(R"XXX(
    if (__atomic_hip_minmax_cas_{scope_key}_v<_Type>) {{
        const bool __store = __memorder >= __ATOMIC_RELEASE;
        _Type __expected;
        __atomic_load_cuda(__ptr, __expected, __store ? __ATOMIC_RELAXED : __memorder, {scope_tag}{{}});
        bool __change = __atomic_hip_fetch_{op}_changes(__expected, __val);
        while ((__store || __change)
               && !__atomic_compare_exchange_cuda(__ptr, &__expected, __change ? __val : __expected, true, __memorder,
                                                  __store ? __ATOMIC_RELAXED : __memorder, {scope_tag}{{}})) {{
            __change = __atomic_hip_fetch_{op}_changes(__expected, __val);
        }}
        return __expected;
    }})XXX",
                                 fmt::arg("scope_key", scope_key),
                                 fmt::arg("scope_tag", scope_tag),
                                 fmt::arg("op", op));
    }
    fetch_ops_body += fmt::format(R"XXX(
template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type __atomic_fetch_{op}_cuda(volatile _Type *__ptr, _Type __val, int __memorder, {scope_tag}) {{
    _Type __ret;
    if (__cuda_fetch_{op}_weak_if_local(__ptr, __val, &__ret)) return __ret;{cas_loop}
    _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED {{ return __hip_atomic_fetch_{op}(__ptr, __val, __memorder, {scope_macro}); }}
}}
)XXX",
                                  fmt::arg("op", op),
                                  fmt::arg("cas_loop", cas_loop),
                                  fmt::arg("scope_tag", scope_tag),
                                  fmt::arg("scope_macro", scope_macro));
  }

  // Optional pointer fetch_sub: only emitted for device/system scope. The
  // in-tree block-scope section omits it for upstream parity. When absent
  // we leave NO blank line between the ptr fetch_add and the next scope
  // block's leading newline -- matches the byte-exact in-tree shape.
  const std::string ptr_fetch_sub = has_ptr_fetch_sub
                                    ? fmt::format(R"XXX(template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type* __atomic_fetch_sub_cuda(_Type *volatile *__ptr, ptrdiff_t __val, int __memorder, {0}) {{
    _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED {{ return __hip_atomic_fetch_add(__ptr, -__val, __memorder, {1}); }}
}}
)XXX",
                                                  scope_tag,
                                                  scope_macro)
                                    : "";

  // Single fmt::format for the entire scope block (g25 / g27 review).
  // Placeholders use named args for readability across this many fields.
  // The '[[maybe_unused]] int __memorder' on thread_fence is upstream-API
  // parity (callers pass __ATOMIC_* constants) -- the HIP body uses scope-
  // based __threadfence_*() builtins that don't take an order.
  fmt::print(out, R"XXX(
static inline _CCCL_DEVICE void __atomic_thread_fence_cuda([[maybe_unused]] int __memorder, {scope_tag}) {{
    {fence_func}();
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_load_cuda(const volatile _Type *__ptr, _Type& __dst, int __memorder, {scope_tag}) {{
    if constexpr (sizeof(_Type) > 8) {{
        static_assert(::cuda::std::__always_false_v<_Type>,
                      ">64-bit atomic load is not supported on HIP (clang HIP __hip_atomic_load caps at 64-bit)");
    }} else {{
        if (__cuda_load_weak_if_local(__ptr, &__dst, sizeof(_Type))) return;
        __dst = __hip_atomic_load(__ptr, __memorder, {scope_macro});
    }}
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_store_cuda(volatile _Type *__ptr, _Type& __val, int __memorder, {scope_tag}) {{
    if constexpr (sizeof(_Type) > 8) {{
        static_assert(::cuda::std::__always_false_v<_Type>,
                      ">64-bit atomic store is not supported on HIP (clang HIP __hip_atomic_store caps at 64-bit)");
    }} else {{
        if (__cuda_store_weak_if_local(__ptr, &__val, sizeof(_Type))) return;
        __hip_atomic_store(__ptr, __val, __memorder, {scope_macro});
    }}
}}

template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE bool __atomic_compare_exchange_cuda(volatile _Type *__ptr, _Type *__expected, const _Type __desired, {cas_param}, int __success_memorder, int __failure_memorder, {scope_tag}) {{
    if constexpr (sizeof(_Type) > 8) {{
        static_assert(::cuda::std::__always_false_v<_Type>,
                      ">64-bit atomic compare_exchange is not supported on HIP (clang HIP __hip_atomic_compare_exchange_{cas_assert_kind} caps at 64-bit)");
        return false;
    }} else {{
        bool __success;
        if (__cuda_compare_exchange_weak_if_local(__ptr, __expected, &__desired, &__success)) return __success;
        {cas_body}
    }}
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_exchange_cuda(volatile _Type* __ptr, _Type& __old, _Type __new, int __memorder, {scope_tag}) {{
    if constexpr (sizeof(_Type) > 8) {{
        static_assert(::cuda::std::__always_false_v<_Type>,
                      ">64-bit atomic exchange is not supported on HIP (clang HIP __hip_atomic_exchange caps at 64-bit)");
    }} else {{
        if (__cuda_exchange_weak_if_local(__ptr, &__new, &__old)) return;
        __old = __hip_atomic_exchange(__ptr, __new, __memorder, {scope_macro});
    }}
}}
{fetch_ops_body}
template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type __atomic_fetch_sub_cuda(volatile _Type *__ptr, _Type __val, int __memorder, {scope_tag}) {{
    _Type __ret;
    if (__cuda_fetch_sub_weak_if_local(__ptr, __val, &__ret)) return __ret;
    _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED {{ return __hip_atomic_fetch_add(__ptr, -__val, __memorder, {scope_macro}); }}
}}

template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type* __atomic_fetch_add_cuda(_Type *volatile *__ptr, ptrdiff_t __val, int __memorder, {scope_tag}) {{
    _LIBCUDACXX_HIP_ATOMIC_FINE_GRAINED {{ return __hip_atomic_fetch_add(__ptr, __val, __memorder, {scope_macro}); }}
}}
{ptr_fetch_sub})XXX",
             fmt::arg("scope_tag", scope_tag),
             fmt::arg("fence_func", fence_func),
             fmt::arg("scope_macro", scope_macro),
             fmt::arg("cas_param", cas_param),
             fmt::arg("cas_assert_kind", cas_assert_kind),
             fmt::arg("cas_body", cas_body),
             fmt::arg("fetch_ops_body", fetch_ops_body),
             fmt::arg("ptr_fetch_sub", ptr_fetch_sub));
}

// Emit a scope block whose every overload is a static_assert at instantiation.
// Used for HIP-unsupported scope tags (today: 'cluster' -- AMDGCN has no
// cluster-scope equivalent and any silent mapping would lie about what was
// actually compiled). The signatures match the supported scopes 1:1 so that
// overload resolution from the public 'cuda::atomic_ref<T, scope>' API picks
// up THESE overloads on cluster scope and produces the static_assert message
// at the right call site, instead of a "no matching function" template-tower.
//
// Body shape: 'static_assert(__always_false_v<_Type>, "<msg>")' is
// value-dependent on the template parameter, so it is NOT evaluated at
// template definition time -- only when the function is instantiated. The
// thread_fence template is a special case (non-template upstream; here we
// add a _Dummy = void parameter to keep the assert value-dependent and
// defer it to instantiation).
inline void FormatHipScopeUnsupported(std::ostream& out, const std::string& scope_tag, const std::string& reason)
{
  // The 7 fetch ops (and/or/xor/add/max/min/sub) plus pointer ops are
  // assembled programmatically and substituted via one placeholder, same
  // pattern as FormatHipScope.
  std::string fetch_ops_body;
  for (const char* op : {"and", "or", "xor", "add", "max", "min", "sub"})
  {
    fetch_ops_body += fmt::format(R"XXX(
template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type __atomic_fetch_{op}_cuda(volatile _Type *, _Type, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
    return _Type{{}};
}}
)XXX",
                                  fmt::arg("op", op),
                                  fmt::arg("scope_tag", scope_tag),
                                  fmt::arg("reason", reason));
  }

  // Single fmt::format for the entire unsupported-scope block (g27 review).
  fmt::print(out, R"XXX(
template <class _Dummy = void>
static inline _CCCL_DEVICE void __atomic_thread_fence_cuda(int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Dummy>, "{reason}");
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_load_cuda(const volatile _Type *, _Type&, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_store_cuda(volatile _Type *, _Type&, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
}}

template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE bool __atomic_compare_exchange_cuda(volatile _Type *, _Type *, const _Type, bool, int, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
    return false;
}}

template<class _Type>
static inline _CCCL_DEVICE void __atomic_exchange_cuda(volatile _Type*, _Type&, _Type, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
}}
{fetch_ops_body}
template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type* __atomic_fetch_add_cuda(_Type *volatile *, ptrdiff_t, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
    return nullptr;
}}
template<class _Type>
[[nodiscard]] static inline _CCCL_DEVICE _Type* __atomic_fetch_sub_cuda(_Type *volatile *, ptrdiff_t, int, {scope_tag}) {{
    static_assert(::cuda::std::__always_false_v<_Type>, "{reason}");
    return nullptr;
}}
)XXX",
             fmt::arg("scope_tag", scope_tag),
             fmt::arg("reason", reason),
             fmt::arg("fetch_ops_body", fetch_ops_body));
}

inline void FormatHip(std::ostream& out)
{
  FormatHipHeader(out);
  FormatHipScope(out,
                 /*scope_key=*/"block",
                 /*scope_tag=*/"__thread_scope_block_tag",
                 /*fence_func=*/"__threadfence_block",
                 /*scope_macro=*/"__HIP_MEMORY_SCOPE_WORKGROUP",
                 /*has_ptr_fetch_sub=*/false,
                 /*cas_branches_on_weak=*/false);
  // Cluster scope is HIP-unsupported (AMDGCN has no equivalent). Emit a
  // signature-matching block that static_asserts at instantiation, BEFORE
  // the device/system scopes -- ordering mirrors the upstream NV file which
  // emits cluster between block and device.
  FormatHipScopeUnsupported(out,
                            /*scope_tag=*/"__thread_scope_cluster_tag",
                            /*reason=*/"thread_scope_cluster is not supported on HIP "
                                       "(AMDGCN has no cluster-scope equivalent)");
  FormatHipScope(out,
                 /*scope_key=*/"device",
                 /*scope_tag=*/"__thread_scope_device_tag",
                 /*fence_func=*/"__threadfence",
                 /*scope_macro=*/"__HIP_MEMORY_SCOPE_AGENT",
                 /*has_ptr_fetch_sub=*/true,
                 /*cas_branches_on_weak=*/false);
  FormatHipScope(out,
                 /*scope_key=*/"system",
                 /*scope_tag=*/"__thread_scope_system_tag",
                 /*fence_func=*/"__threadfence_system",
                 /*scope_macro=*/"__HIP_MEMORY_SCOPE_SYSTEM",
                 /*has_ptr_fetch_sub=*/true,
                 /*cas_branches_on_weak=*/true);
  FormatHipFooter(out);
}

#endif // HIP_INTRINSICS_H
