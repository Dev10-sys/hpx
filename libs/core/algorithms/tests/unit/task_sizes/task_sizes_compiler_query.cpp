//  Copyright (c) 2026 Dev10-sys
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Stands for the compiler's pass plugin in task_sizes_compiler.cpp: every
// function runs for 0.5 ns. The query the HPX headers define, which returns
// zero, is weak, so that the linker takes this one.

#include <cstdint>

#if defined(__clang__) && !defined(_MSC_VER)
extern "C" std::int64_t hpx_task_time_ps_v1(void (*)()) noexcept
{
    return 500;
}
#endif
